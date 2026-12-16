"""Advisory storage-admission observation at the Hermes dispatch boundary.

Integrates Hermes dispatches with the hermes-janitor advisory launcher
(``hermes_janitor.launcher``, accepted with PR #58; issues Zutfen-LLC/
hermes-janitor#39 and #49). **Observation-only and disabled by default**:
when ``storage_admission.enabled`` is false (the shipped default), no
janitor module is imported, no state file is touched, no thread is started,
and dispatch behavior is byte-for-byte unchanged.

When enabled, every ``AIAgent.run_conversation`` dispatch attempt (CLI
one-shot and interactive turns, gateway turns, cron runs, and delegated
subagent children — they all funnel through that facade):

* declares a structured workload estimate (``WorkloadEstimate``, schema
  version 1): stable assignment id (the session id), a unique
  dispatch-attempt id (the relay turn id), the configured storage budget
  class (``class_agent`` / ``class_subagent``), per-domain estimates for
  the configured domains (``None`` = undeclared, so shadow evaluation
  resolves the class default; explicit overrides via ``peak_bytes`` /
  ``inode_estimate`` / ``cache_miss_bytes``), provenance, and schema
  version. Legacy/unknown-class invocations degrade to the launcher's
  legacy handling (``evaluation-unavailable`` with the dispatch still
  accounted) — never a dispatch failure;
* runs ``launcher.begin_advisory`` under one bounded deadline
  (``timeout_seconds``, default 10 s): the advisory record is
  ``would-admit``, ``would-refuse``, or ``evaluation-unavailable`` and is
  persisted in the janitor ``CommitmentStore`` so concurrent and nested
  dispatches see each other's live demand. Fresh observations come from
  the janitor collector snapshot (``observation_snapshot_path``) via
  ``domains.snapshot_provider``; missing snapshot evidence fails closed
  inside the advisory record and NEVER blocks the dispatch;
* heartbeats the attempt while it runs (daemon thread, ``heartbeat_seconds``);
* settles the attempt at dispatch end: ``complete`` on a returned result,
  ``cancel`` on interruption or exception. Terminal attempts never
  resurrect; unrecorded/uncertain coverage stays explicitly uncertain
  (never a fabricated known-empty ledger). Settle joins the heartbeat
  thread with a 5 s bound, so a settle during an in-flight heartbeat RPC
  (itself bounded by the advisory deadline) may add up to ~5 s once; the
  thread is a daemon and never blocks interpreter exit.

Non-blocking guarantees (proven by tests, mirrors the janitor launcher
contract): an advisory would-refuse result, an unavailable evaluation, a
janitor import failure, an unwritable or corrupt commitment store, or any
exception raised inside this module can never prevent, suspend, or cancel
an otherwise-valid dispatch. All module entry points swallow and log every
internal error and return ``None`` / no-op instead.

Reservation correlation: this module never calls
``reserve``/``reserve_multi``/``release`` and creates no authoritative
reservation. When ``ledger_path`` names the janitor reservation ledger,
``begin_advisory`` merges reservation-backed coverage at read time
(FIX4): live authoritative reservations created by OTHER cooperating
launchers are accounted exactly once, and a missing/unavailable ledger is
explicit uncertainty — never a proven-empty one. Hermes dispatches
themselves are genuinely unreserved under this integration; that is
reported as advisory-store coverage, not as reservation-backed coverage.

Rollback: set ``storage_admission.enabled: false`` (default) and delete
the optional state file. No other state is written; no configuration or
dispatch semantics change when disabled.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("agent.storage_admission")

DEFAULT_LIBRARY_PATH = "/usr/local/libexec/hermes-janitor"
DEFAULT_OBSERVATION_SNAPSHOT_PATH = "/var/lib/hermes-janitor/domains-observation.json"
# Only the advisory mode exists in this integration. Anything else is
# fail-closed disabled (the authoritative reservation path remains the
# janitor launcher's own, never wired from Hermes by this module).
_ADVISORY_MODE = "advisory"

_launcher_cache: dict = {}
_launcher_lock = threading.Lock()
_store_cache: dict = {}
_store_lock = threading.Lock()
_config_cache: dict = {}


def _settings() -> dict:
    """Effective storage_admission settings (defaults deep-merged by load_config)."""
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        section = cfg.get("storage_admission") if isinstance(cfg, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception as exc:  # config problems disable the integration
        logger.debug("storage_admission: config unavailable (%s)", exc)
        return {}


def _enabled(settings: dict | None = None) -> bool:
    s = settings if settings is not None else _settings()
    if not s.get("enabled"):
        return False
    mode = s.get("mode", _ADVISORY_MODE)
    if mode != _ADVISORY_MODE:
        logger.warning(
            "storage_admission: refusing mode %r (only %r exists here); "
            "integration stays disabled", mode, _ADVISORY_MODE)
        return False
    return True


def _load_launcher(library_path: str):
    """Import hermes_janitor.launcher from library_path (cached, guarded).

    The imported package must resolve INSIDE the configured library
    directory: the integration binds exactly the configured janitor
    install (deployment integrity), never a same-named module found
    elsewhere on sys.path. Any other origin — or any import failure —
    makes the launcher unavailable (``evaluation-unavailable``), never a
    dispatch failure.
    """
    path = os.path.abspath(library_path or DEFAULT_LIBRARY_PATH)
    with _launcher_lock:
        cached = _launcher_cache.get(path)
    if cached is not None:
        return cached
    try:
        if path not in sys.path:
            sys.path.insert(0, path)
        from hermes_janitor import launcher as launcher_mod

        module_root = os.path.dirname(
            os.path.dirname(os.path.abspath(launcher_mod.__file__)))
        if module_root != path:
            logger.warning(
                "storage_admission: refusing hermes_janitor from %s "
                "(configured library is %s)", module_root, path)
            with _launcher_lock:
                _launcher_cache[path] = False
            return False
        with _launcher_lock:
            _launcher_cache[path] = launcher_mod
        return launcher_mod
    except BaseException as exc:
        logger.warning(
            "storage_admission: janitor launcher unavailable from %s (%s)",
            path, exc)
        with _launcher_lock:
            _launcher_cache[path] = False
        return False


def _store_for(state_path: str, ledger_path: str, launcher_mod):
    """Process-wide CommitmentStore per resolved state path."""
    path = os.path.abspath(state_path)
    key = (path, os.path.abspath(ledger_path) if ledger_path else "")
    with _store_lock:
        store = _store_cache.get(key)
    if store is not None:
        return store
    try:
        store = launcher_mod.CommitmentStore(
            path, ledger_path=ledger_path or None)
        # First-use header: initialize() writes a header ONLY on an
        # absent/empty file (a no-op on an existing store), so coverage
        # becomes positively known-empty for a fresh store instead of
        # permanently uncertain. An initialize failure leaves coverage
        # honestly uncertain (never blocks anything).
        try:
            store.initialize(now=time.time())
        except BaseException as exc:
            logger.debug(
                "storage_admission: store initialize failed (%s)", exc)
        with _store_lock:
            _store_cache.setdefault(key, store)
            store = _store_cache[key]
        return store
    except BaseException as exc:
        logger.warning(
            "storage_admission: commitment store unavailable at %s (%s)",
            path, exc)
        return None


def _estimate(launcher_mod, settings: dict, *, assignment_id: str,
              attempt_id: str, platform: str):
    """Structured estimate; raises launcher.EstimateError on malformed config."""
    if platform == "subagent":
        storage_class = settings.get("class_subagent") or settings.get(
            "class_agent")
    else:
        storage_class = settings.get("class_agent")
    if storage_class is not None and not isinstance(storage_class, str):
        storage_class = None  # unknown class → legacy launcher handling
    domains = settings.get("domains")
    if not isinstance(domains, (list, tuple)) or not domains:
        domains = ("root", "workspace")
    peak = settings.get("peak_bytes")
    inodes = settings.get("inode_estimate")
    cache_miss = settings.get("cache_miss_bytes")
    cache_miss = 0 if cache_miss is None else cache_miss
    # Provenance must describe the DECLARED shape: an explicitly
    # configured peak/inode, or a nonzero cache-miss. The neutral
    # defaults (undeclared peaks, cache_miss 0) are class-default
    # resolution, not an explicit estimate.
    explicit = (peak is not None or inodes is not None
                or cache_miss != 0)
    legs = tuple(
        launcher_mod.DomainEstimate(
            domain=str(d),
            peak_bytes=peak if isinstance(peak, int) else None,
            inode_estimate=inodes if isinstance(inodes, int) else None,
            cache_miss_bytes=cache_miss if isinstance(cache_miss, int) else 0,
        )
        for d in dict.fromkeys(str(d) for d in domains))
    return launcher_mod.WorkloadEstimate(
        assignment_id=assignment_id,
        dispatch_attempt_id=attempt_id,
        domains=legs,
        storage_class=storage_class,
        provenance=(
            "hermes-storage-admission:explicit-estimates" if explicit
            else "hermes-storage-admission:class-defaults"),
    )


def _observation_provider(settings: dict, launcher_mod):
    """Fresh-observation provider for ONE dispatch attempt.

    The launcher queries a provider with a single ``domain`` argument and
    expects *classified* ``DomainObservation``s. The janitor's own domain
    configurations (its ``[[domain]]`` sections: mountpoints, thresholds,
    reserve/inode floors, identity expectations) classify each snapshot
    entry via ``domains.observe_domain`` — the same consumption path the
    scheduled maintenance tick uses. The janitor Config parse is cached
    per process (static configuration), but a FRESH snapshot provider is
    built for every call so each dispatch reads the collector's CURRENT
    document — never one frozen at process start. Without a snapshot
    path the evaluation is honestly ``evaluation-unavailable``;
    missing/unreadable snapshot evidence or an unknown domain fails
    closed inside the advisory record and never blocks the dispatch.
    """
    snapshot_path = settings.get("observation_snapshot_path")
    if snapshot_path is None:
        snapshot_path = DEFAULT_OBSERVATION_SNAPSHOT_PATH
    if not snapshot_path:
        return None  # explicitly unconfigured: evaluation-unavailable
    config_path = settings.get("janitor_config_path") or ""
    try:
        from hermes_janitor import config as janitor_config
        from hermes_janitor import domains as domains_mod

        resolved_config = config_path or janitor_config.default_config_path()
        if not resolved_config:
            logger.warning(
                "storage_admission: no janitor config found for domain "
                "classification; advisory evaluation stays unavailable")
            return None
        cfg_key = os.path.abspath(resolved_config)
        with _launcher_lock:
            domain_cfgs = _config_cache.get(cfg_key)
        if domain_cfgs is None:
            cfg = janitor_config.load_config(resolved_config)
            domain_cfgs = {d.id: d for d in cfg.domains}
            with _launcher_lock:
                _config_cache[cfg_key] = domain_cfgs

        def provider(domain):
            dcfg = domain_cfgs.get(domain)
            if dcfg is None:
                raise KeyError(
                    f"domain {domain!r} absent from janitor config "
                    f"{resolved_config}")
            # Fresh snapshot provider per dispatch: the closure re-reads
            # the collector document lazily on first query, so the
            # evaluation always sees the current collection.
            raw_provider = domains_mod.snapshot_provider(snapshot_path)
            return domains_mod.observe_domain(
                dcfg, lambda _mid, _mp: raw_provider(domain, dcfg.mountpoint),
                now=time.time())

        return provider
    except BaseException as exc:
        logger.warning(
            "storage_admission: observation provider unavailable (%s)", exc)
        return None


@dataclass
class DispatchObservation:
    """Live advisory observation of one dispatch attempt."""

    handle: Any = None
    record: Any = None
    assignment_id: str = ""
    dispatch_attempt_id: str = ""
    platform: str = ""
    storage_class: Any = None
    _settle_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False)
    _settled: bool = field(default=False, repr=False)
    _hb_stop: threading.Event = field(
        default_factory=threading.Event, repr=False)
    _hb_thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def status(self):
        return getattr(self.record, "status", None)


def _heartbeat_loop(observation: DispatchObservation, interval: float):
    while not observation._hb_stop.wait(interval):
        try:
            observation.handle.heartbeat()
        except BaseException as exc:
            logger.debug(
                "storage_admission: heartbeat failed for %s (%s)",
                observation.dispatch_attempt_id, exc)


def begin_dispatch(agent, *, platform: str, session_id: str,
                   task_id: str, relay_turn_id: str) -> DispatchObservation | None:
    """Begin the advisory observation of one dispatch attempt.

    Returns ``None`` when the integration is disabled or any part of the
    advisory path fails — the dispatch ALWAYS proceeds either way and this
    call never raises. Worst-case added dispatch latency is the configured
    ``timeout_seconds`` (janitor-enbounded deadline, default 10 s); with a
    healthy store it is a few milliseconds.
    """
    try:
        settings = _settings()
        if not _enabled(settings):
            return None
        launcher_mod = _load_launcher(
            str(settings.get("library_path") or DEFAULT_LIBRARY_PATH))
        if not launcher_mod:
            return None
        assignment_id = str(session_id or task_id or relay_turn_id)
        attempt_id = str(relay_turn_id or task_id or f"{assignment_id}:{time.time()}")
        state_path = settings.get("state_path")
        if not state_path:
            try:
                from hermes_constants import get_hermes_home

                state_path = str(
                    get_hermes_home() / "storage-admission" / "commitments.jsonl")
            except BaseException:
                logger.warning(
                    "storage_admission: no state_path and no Hermes home; "
                    "advisory evaluation runs storeless")
                state_path = ""
        store = None
        if state_path:
            store = _store_for(state_path,
                               settings.get("ledger_path") or "",
                               launcher_mod)
        estimate = _estimate(
            launcher_mod, settings, assignment_id=assignment_id,
            attempt_id=attempt_id, platform=platform)
        record, handle = launcher_mod.begin_advisory(
            estimate,
            _observation_provider(settings, launcher_mod),
            commitment_store=store,
            now=time.time(),
            timeout_seconds=settings.get("timeout_seconds"),
            ttl_seconds=settings.get("ttl_seconds"),
            ledger_path=settings.get("ledger_path") or None,
            new_launch=True,
        )
        try:
            observation = DispatchObservation(
                handle=handle, record=record, assignment_id=assignment_id,
                dispatch_attempt_id=attempt_id, platform=platform,
                storage_class=getattr(estimate, "storage_class", None))
            try:
                interval = settings.get("heartbeat_seconds")
                interval = 300.0 if interval is None else float(interval)
            except (TypeError, ValueError):
                interval = 300.0
            if handle is not None and interval > 0:
                observation._hb_thread = threading.Thread(
                    target=_heartbeat_loop,
                    args=(observation, interval), name="storage-admission-hb",
                    daemon=True)
                observation._hb_thread.start()
            logger.info(
                "storage_admission: %s attempt=%s assignment=%s platform=%s "
                "class=%s reasons=%s",
                observation.status, attempt_id, assignment_id, platform,
                observation.storage_class,
                ",".join(list(getattr(record, "reasons", []) or [])[:8]) or "-")
        except BaseException as exc:
            # The attempt is already recorded in the store: if the
            # observation cannot be handed to the caller (thread start
            # failed, logging raised), cancel it immediately so no
            # orphaned live commitment outlives this call.
            logger.warning(
                "storage_admission: begin failed after recording attempt "
                "%s (%s); cancelling the recorded attempt", attempt_id, exc)
            try:
                if handle is not None:
                    handle.cancel()
            except BaseException:
                logger.debug(
                    "storage_admission: post-begin cancel failed for %s",
                    attempt_id)
            return None
        return observation
    except BaseException as exc:
        # An advisory failure must never surface into the dispatch path.
        logger.warning("storage_admission: begin failed (%s)", exc)
        return None


def settle_dispatch(observation: DispatchObservation | None,
                    result=None, error: BaseException | None = None) -> None:
    """Settle one dispatch attempt (complete / cancel). Never raises.

    Mapping: exception or interrupted result → ``cancel``; a returned
    result (success or structured failure) → ``complete``. Idempotent;
    terminal and expired attempts never resurrect (janitor contract).
    """
    if observation is None:
        return
    try:
        with observation._settle_lock:
            if observation._settled:
                return
            observation._settled = True
        observation._hb_stop.set()
        hb = observation._hb_thread
        if hb is not None and hb.is_alive() and hb is not threading.current_thread():
            hb.join(timeout=5.0)
        interrupted = False
        if isinstance(result, dict):
            interrupted = (
                result.get("interrupted") is True
                or result.get("turn_exit_reason") == "interrupted")
        cancel = error is not None or interrupted
        if observation.handle is not None:
            transition = getattr(
                observation.handle,
                "cancel" if cancel else "complete", None)
            receipt = transition() if callable(transition) else None
            logger.info(
                "storage_admission: settled attempt=%s as %s receipt=%s",
                observation.dispatch_attempt_id,
                "cancelled" if cancel else "completed",
                receipt if isinstance(receipt, dict) else "-")
    except BaseException as exc:
        logger.debug(
            "storage_admission: settle failed for %s (%s)",
            getattr(observation, "dispatch_attempt_id", "?"), exc)
