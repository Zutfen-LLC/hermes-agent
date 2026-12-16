"""Advisory storage-admission integration tests (hermes-janitor #39/#49).

These tests exercise the real ``hermes_janitor.launcher`` (accepted PR #58)
through the integration module's own ``library_path`` mechanism. The
janitor library is resolved from ``HERMES_JANITOR_LIBRARY_PATH`` (default:
the production install at ``/usr/local/libexec/hermes-janitor``); without
it the tests skip — the integration itself treats a missing library as
``evaluation-unavailable`` and never blocks a dispatch.

The observation fixture uses the janitor's own production collection path
against the host's real root mount (``load_host_mount_table`` /
``live_provider`` / ``write_observation_snapshot``), so identity binding,
freshness and classification behave exactly as in deployment. Capacity
demand is made deterministic through explicit estimate overrides, not by
manufacturing observations.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from agent import storage_admission as sa

JANITOR_LIB = os.environ.get(
    "HERMES_JANITOR_LIBRARY_PATH", "/usr/local/libexec/hermes-janitor")
JANITOR_MISSING = not Path(JANITOR_LIB, "hermes_janitor", "launcher.py").exists()

pytestmark = pytest.mark.skipif(
    JANITOR_MISSING, reason="hermes_janitor library not available")

GiB = 1024 ** 3


@pytest.fixture(autouse=True)
def _reset_integration_caches():
    original_settings = sa._settings
    sa._launcher_cache.clear()
    sa._store_cache.clear()
    sa._config_cache.clear()
    yield
    sa._settings = original_settings
    sa._launcher_cache.clear()
    sa._store_cache.clear()
    sa._config_cache.clear()


class JanitorEnv:
    """Real-topology janitor domain config + live observation snapshot."""

    def __init__(self, tmp_path):
        if JANITOR_LIB not in sys.path:
            sys.path.insert(0, JANITOR_LIB)
        from hermes_janitor import config as janitor_config
        from hermes_janitor import domains as janitor_domains

        self.janitor_domains = janitor_domains
        self.snapshot_path = tmp_path / "domains-observation.json"
        self.config_path = tmp_path / "janitor.toml"
        # Production collection path for the host's real root mount: the
        # same identity the deployed collector binds (uuid/source/device).
        live = janitor_domains.live_provider(
            "root", "/", mount_table=janitor_domains.load_host_mount_table())
        if live.error is not None or not live.uuid:
            pytest.skip("real root mount identity unavailable")
        self.config_path.write_text(f"""
[filesystem]
path = "/"

[[domain]]
id = "root"
mountpoint = "/"
role = "persistent"
expected_uuid = "{live.uuid}"
expected_source = "{live.source}"
expected_fstype = "{live.fstype}"
healthy_gib = 100
normal_gib = 50
maintenance_gib = 25
critical_gib = 10
reserve_floor_gib = 40
inode_floor = 1000000
""")
        self.cfg = janitor_config.load_config(str(self.config_path))
        self.write_snapshot()

    def write_snapshot(self, *, stale_seconds=None):
        now = None if stale_seconds is None else time.time() - stale_seconds
        return self.janitor_domains.write_observation_snapshot(
            self.cfg, str(self.snapshot_path), now=now)


@pytest.fixture
def env(tmp_path):
    return JanitorEnv(tmp_path)


def make_settings(env, tmp_path, **overrides):
    settings = {
        "enabled": True,
        "mode": "advisory",
        "library_path": JANITOR_LIB,
        "state_path": str(tmp_path / "commitments.jsonl"),
        "ledger_path": "",
        "observation_snapshot_path": str(env.snapshot_path),
        "janitor_config_path": str(env.config_path),
        "timeout_seconds": 5.0,
        "heartbeat_seconds": 0,
        "ttl_seconds": None,
        "class_agent": "routine-implementation",
        "class_subagent": "routine-implementation",
        "domains": ["root"],
        "peak_bytes": None,
        "inode_estimate": None,
        "cache_miss_bytes": 0,
    }
    settings.update(overrides)
    return settings


def begin(env, tmp_path, settings, *, platform="cli", session="sess-1",
          task="t1", relay=None):
    relay = relay or f"{session}:{task}:0000"
    return sa.begin_dispatch(
        object(), platform=platform, session_id=session, task_id=task,
        relay_turn_id=relay), relay


def store_of():
    assert sa._store_cache, "commitment store was never created"
    return next(iter(sa._store_cache.values()))


def janitor_env_live_root():
    """Production-shaped raw reading of the host's real root mount."""
    from hermes_janitor import domains as janitor_domains

    return janitor_domains.live_provider(
        "root", "/", mount_table=janitor_domains.load_host_mount_table())


class TestDisabledByDefault:
    def test_disabled_makes_no_imports_and_no_state(self, tmp_path):
        sa._settings = lambda: {}
        state = tmp_path / "commitments.jsonl"
        assert sa.begin_dispatch(
            object(), platform="cli", session_id="s", task_id="t",
            relay_turn_id="r") is None
        assert not state.exists()
        assert not sa._launcher_cache

    def test_non_advisory_mode_fails_closed_disabled(self, tmp_path, env):
        settings = make_settings(env, tmp_path, mode="enforced")
        sa._settings = lambda: settings
        observation, _ = begin(env, tmp_path, settings)
        assert observation is None
        assert not sa._launcher_cache


class TestEnabledAdvisory:
    def test_class_default_provenance_with_shipped_defaults(self, env, tmp_path):
        # Reviewer probe (039-core review): shipped defaults (undeclared
        # peaks, cache_miss 0) must be class-default resolution, never
        # mislabelled as explicit estimates.
        settings = make_settings(env, tmp_path)
        assert settings["peak_bytes"] is None
        assert settings["inode_estimate"] is None
        assert settings["cache_miss_bytes"] == 0
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation.status == "would-admit", observation.record.reasons
        assert observation.record.provenance == (
            "hermes-storage-admission:class-defaults")

    def test_observation_provider_reads_current_snapshot_per_dispatch(
            self, env, tmp_path):
        # Reviewer probe (039-core review): a long-lived process must see
        # collector snapshot REWRITES — the snapshot document is re-read
        # per dispatch, never frozen at first use.
        settings = make_settings(env, tmp_path)
        launcher_mod = sa._load_launcher(JANITOR_LIB)
        first = sa._observation_provider(settings, launcher_mod)
        assert callable(first)
        obs1 = first("root")
        assert obs1.is_fresh
        env.write_snapshot(stale_seconds=3600)
        second = sa._observation_provider(settings, launcher_mod)
        obs2 = second("root")
        # A fresh provider re-reads the rewritten document: the stale
        # collection is classified UNKNOWN, unlike the first HEALTHY
        # read — the document is not frozen at first use.
        assert obs2.classification == "UNKNOWN"
        # The first read classified the live collection into a usable
        # band (band varies with real host headroom).
        assert obs1.classification in ("HEALTHY", "NORMAL", "MAINTENANCE")

    def test_post_begin_failure_cancels_recorded_attempt(self, env, tmp_path):
        # Reviewer probe (039-core review): if anything fails between
        # recording the attempt and handing the observation to the
        # caller, the recorded live attempt must be cancelled — never
        # orphaned until TTL.
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000,
            heartbeat_seconds=300)  # force the heartbeat-thread start path
        sa._settings = lambda: settings

        real_thread = threading.Thread

        class ExplodingThread(real_thread):
            def __init__(self, *args, **kwargs):
                raise RuntimeError("thread start unavailable")

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(sa.threading, "Thread", ExplodingThread)
        try:
            observation, relay = begin(env, tmp_path, settings)
        finally:
            monkeypatch.undo()
        assert observation is None  # dispatch proceeds unaffected
        snap = store_of().snapshot(now=time.time())
        assert [a["dispatch_attempt_id"] for a in snap.live_attempts] == []

    def test_heartbeat_thread_ticks_and_stops_on_settle(self, env, tmp_path):
        # The integration's own heartbeat thread records live attempts
        # while the dispatch runs and stops cleanly on settle.
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000,
            heartbeat_seconds=1)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation.status == "would-admit"
        time.sleep(2.3)  # two tick windows of the 1 s heartbeat
        rows = store_of().attempt_record(relay, now=time.time())
        assert rows is not None
        sa.settle_dispatch(observation, result={"final_response": "done"})
        settled_at = time.time()
        time.sleep(2.2)  # one more tick window: no post-settle heartbeats
        assert store_of().snapshot(
            now=settled_at).live_attempts == ()

    def test_would_admit_records_structured_estimate(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation is not None
        assert observation.status == "would-admit", observation.record.reasons
        record = observation.record
        assert record.assignment_id == "sess-1"
        assert record.dispatch_attempt_id == relay
        assert record.storage_class == "routine-implementation"
        assert record.estimate_schema_version == 1
        assert record.provenance.startswith("hermes-storage-admission:")
        assert record.authoritative is False
        assert record.blocking is False
        snap = store_of().snapshot(now=time.time())
        assert snap.known
        assert [a["dispatch_attempt_id"] for a in snap.live_attempts] == [relay]
        attempt = store_of().attempt_record(relay, now=time.time())
        assert attempt["assignment_id"] == "sess-1"
        assert attempt["storage_class"] == "routine-implementation"
        assert set(attempt["domains"]) == {"root"}

    def test_subagent_class_selected_by_platform(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, class_subagent="documentation-review",
            peak_bytes=256 * 1024 * 1024, inode_estimate=1000)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings, platform="subagent")
        assert observation.status == "would-admit", observation.record.reasons
        assert observation.storage_class == "documentation-review"
        attempt = store_of().attempt_record(relay, now=time.time())
        assert attempt["storage_class"] == "documentation-review"

    def test_would_refuse_does_not_block_and_still_accounts(self, env, tmp_path):
        # Demand far beyond the domain's real headroom: deterministic
        # refusal shaped by the estimate, not by manufactured observations.
        settings = make_settings(env, tmp_path, peak_bytes=10 ** 7 * GiB,
                                 inode_estimate=10 ** 9)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation.status == "would-refuse"
        assert observation.record.blocking is False
        # The dispatch attempt is still accounted for later dispatches.
        snap = store_of().snapshot(now=time.time())
        assert [a["dispatch_attempt_id"] for a in snap.live_attempts] == [relay]

    def test_missing_library_returns_none_dispatch_unaffected(self, env, tmp_path):
        settings = make_settings(env, tmp_path, library_path="/nonexistent/lib")
        sa._settings = lambda: settings
        observation, _ = begin(env, tmp_path, settings)
        assert observation is None  # dispatch proceeds: begin returned None

    def test_unwritable_store_returns_unavailable_record(self, env, tmp_path):
        ro = tmp_path / "read-only-dir"
        ro.mkdir()
        os.chmod(ro, 0o500)
        settings = make_settings(
            env, tmp_path, state_path=str(ro / "nested" / "c.jsonl"),
            observation_snapshot_path="")
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation is not None
        assert observation.status == "evaluation-unavailable"
        assert observation.record.blocking is False
        os.chmod(ro, 0o700)

    def test_stale_snapshot_fails_closed_in_record_only(self, env, tmp_path):
        env.write_snapshot(stale_seconds=3600)
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        observation, _ = begin(env, tmp_path, settings)
        assert observation.status in ("would-refuse", "evaluation-unavailable")
        assert observation.record.blocking is False

    def test_duplicate_launch_of_terminal_attempt_never_resurrects(
            self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        first, relay = begin(env, tmp_path, settings)
        assert first.status == "would-admit"
        sa.settle_dispatch(first, result={"final_response": "done"})
        duplicate, _ = begin(env, tmp_path, settings, relay=relay)
        assert duplicate.status == "evaluation-unavailable"
        assert any("commitment-begin-rejected" in r
                   for r in duplicate.record.reasons)
        snap = store_of().snapshot(now=time.time())
        assert snap.live_attempts == ()

    def test_settle_mapping_complete_cancel_and_idempotence(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        obs_ok, _ = begin(env, tmp_path, settings, session="a", task="1")
        obs_cancel, _ = begin(env, tmp_path, settings, session="b", task="2")
        obs_err, _ = begin(env, tmp_path, settings, session="c", task="3")
        sa.settle_dispatch(obs_ok, result={"final_response": "done"})
        sa.settle_dispatch(obs_cancel, result={"interrupted": True})
        sa.settle_dispatch(obs_err, error=RuntimeError("boom"))
        live = {a["dispatch_attempt_id"]
                for a in store_of().snapshot(now=time.time()).live_attempts}
        assert live == set()
        # Idempotent: settling again never raises and never resurrects.
        sa.settle_dispatch(obs_ok, result={"final_response": "done"})
        assert store_of().snapshot(now=time.time()).live_attempts == ()
        # settle(None) is a no-op.
        sa.settle_dispatch(None, result={})

    def test_heartbeat_expiry_and_restart(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000,
            ttl_seconds=60)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation.status == "would-admit"
        snap = store_of().snapshot(now=time.time())
        assert [a["dispatch_attempt_id"] for a in snap.live_attempts] == [relay]
        # Heartbeat extends the attempt TTL.
        observation.handle.heartbeat(now=time.time(), ttl_seconds=600)
        snap = store_of().snapshot(now=time.time())
        assert relay in [a["dispatch_attempt_id"] for a in snap.live_attempts]
        # A restart of the integration (fresh caches) recovers the same
        # persisted attempt from the store fold.
        sa._store_cache.clear()
        restarted = sa.begin_dispatch(
            object(), platform="cli", session_id="sess-1", task_id="t1",
            relay_turn_id="restart-view")
        assert restarted is not None
        snap = store_of().snapshot(now=time.time())
        assert relay in [a["dispatch_attempt_id"] for a in snap.live_attempts]


class TestConcurrencyAndAccounting:
    def test_two_concurrent_dispatches_both_counted(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        results = {}

        def run(tag):
            results[tag] = sa.begin_dispatch(
                object(), platform="cli", session_id=f"s-{tag}",
                task_id=tag, relay_turn_id=f"att-{tag}")

        threads = [threading.Thread(target=run, args=(t,)) for t in "ab"]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert all(o.status == "would-admit" for o in results.values())
        snap = store_of().snapshot(now=time.time())
        assert len(snap.live_attempts) == 2
        assert snap.commitments_bytes["root"] == 2 * GiB

    def test_class_concurrency_cap_refuses_second_substantial(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, class_agent="substantial-qualification",
            peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        first, _ = begin(env, tmp_path, settings, session="s1", task="1")
        assert first.status == "would-admit", first.record.reasons
        second, _ = begin(env, tmp_path, settings, session="s2", task="2")
        assert second.status == "would-refuse", second.record.reasons
        # Both attempts are recorded: a refusal is advisory only.
        snap = store_of().snapshot(now=time.time())
        assert len(snap.live_attempts) == 2

    def test_reserved_demand_correlated_via_ledger(self, env, tmp_path):
        from hermes_janitor import admission as janitor_admission

        ledger = tmp_path / "reservations-ledger"
        janitor_admission.live_reservations(ledger, now=time.time())
        live = janitor_env_live_root()
        snapshot = janitor_admission.CapacitySnapshot(
            "/", live.available_bytes, live.inodes_free, live.capacity_bytes,
            time.time(), domain="root", device=live.device,
            filesystem_uuid=live.uuid, source=live.source, mountpoint="/",
            fstype=live.fstype, inodes_total=live.inodes_total,
            inodes_used=live.inodes_used)
        decision = janitor_admission.reserve_multi(
            ledger, run_id="cooperating-launcher",
            domain_requests=[janitor_admission.DomainRequest(
                "root", 8 * GiB, 1000, snapshot=snapshot,
                expected_uuid=live.uuid, expected_device=live.device,
                expected_source=live.source, expected_mountpoint="/")],
            storage_class="compilation-integration", now=time.time())
        assert decision.admitted, decision.reasons
        settings = make_settings(
            env, tmp_path, ledger_path=str(ledger),
            peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation.status == "would-admit", observation.record.reasons
        snap = store_of().snapshot(now=time.time())
        # Reservation-backed coverage: the cooperating launcher's live
        # reservation is accounted exactly once alongside the unreserved
        # Hermes dispatch attempt.
        assert snap.coverage_scope == "reservation-backed"
        assert decision.reservation_id in snap.reservation_ids
        assert relay in [a["dispatch_attempt_id"] for a in snap.live_attempts]

    def test_missing_ledger_is_explicit_uncertainty(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, ledger_path=str(tmp_path / "absent-ledger"),
            peak_bytes=1 * GiB, inode_estimate=1000)
        sa._settings = lambda: settings
        observation, _ = begin(env, tmp_path, settings)
        assert observation is not None
        snap = store_of().snapshot(now=time.time())
        # A missing ledger is never a proven-empty one.
        assert snap.coverage_scope != "reservation-backed" or not snap.known
        assert snap.reservation_ids == ()

    def test_explicit_overrides_shape_the_estimate(self, env, tmp_path):
        settings = make_settings(
            env, tmp_path, peak_bytes=1 * GiB, inode_estimate=1000,
            cache_miss_bytes=512 * 1024 * 1024)
        sa._settings = lambda: settings
        observation, relay = begin(env, tmp_path, settings)
        assert observation.status == "would-admit", observation.record.reasons
        assert "explicit-estimates" in observation.record.provenance
        attempt = store_of().attempt_record(relay, now=time.time())
        leg = attempt["domains"]["root"]
        assert leg["peak_bytes"] == 1 * GiB
        assert leg["inode_estimate"] == 1000
        assert leg["cache_miss_bytes"] == 512 * 1024 * 1024
