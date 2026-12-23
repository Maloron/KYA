"""Use the real v2 ledger and local benchmark transport. No model or secret required."""

import json
from contextlib import closing
from copy import deepcopy
from types import SimpleNamespace

import pytest

from kya import baseline, live, monitor, monitor_config, quality, quality_evidence
from kya.monitor_store import Ledger, connect


@pytest.fixture
def bench(tmp_path, monkeypatch, request):
    monkeypatch.setattr(live, "_post", lambda *_a, **_kw: pytest.fail("network"))
    target = {
        "id": "probe",
        "model": "model-a",
        "api": "messages",
        "base_url": "https://provider.example/v1",
        "key_env": "KYA_MONITOR_KEY_TEST",
        "provider_model": "vendor-alias",
        "case": "quality.json",
        "interval_sec": 3600,
        "reserve_usd_per_call": "0.001",
        **getattr(request, "param", {}),
    }
    cfg = {"daily_calls": 1000, "daily_budget_usd": "1", "targets": [target]}
    obj = SimpleNamespace(config=cfg, path=tmp_path / "bench.db", now=10_000_000)
    schedule = monitor_config.parse(cfg)
    probe = obj.probe = schedule.probes[0]
    with closing(connect(obj.path)) as db:
        db.execute("PRAGMA journal_mode=delete")
        obj.db = db
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")

        def step(*wrong, skip=0, pending=False, configured=True, partial=False):
            obj.now += probe.interval * (1 + skip)
            sid, block, _ = ledger.claim(probe, schedule, obj.now, configured=configured)
            if pending:
                return
            result = monitor._measure(probe, None, obj.now, block)
            if wrong or partial:
                tasks = quality.TASKS[:2] if partial else quality.TASKS
                result["quality"] = quality.score({task.id: i not in wrong for i, task in enumerate(tasks)})
                if partial:
                    result.update(outcome="quota", http=429, calls=3, reason="limited")
            return ledger.finish(probe, sid, result, ended=obj.now)

        def read(**kwargs):
            opts = {"simulate": True, "now": obj.now, **kwargs}
            return quality_evidence.read(obj.config, obj.path, "probe", **opts)

        obj.step, obj.read = step, read
        yield obj


@pytest.mark.parametrize("bench", [{"case": "quality.sse", "auth": "bearer"}], indirect=True)
def test_stream_bearer_binding(bench):
    for _ in range(4):
        bench.step()
    result = bench.read()
    assert result["status"] == "STABLE" and result["case"] == "quality.sse"
    assert result["_auth_mode"] == "bearer"


def test_frozen_skills_and_recovery(bench):
    assert bench.read()["status"] == "NO_DATA" and bench.read()["at"] is None
    for _ in range(3):
        bench.step(0, 1)
        assert bench.read()["status"] == "LEARNING"
    bench.step(2, 3)
    first = bench.read()
    assert first["status"] == "WATCH" and first["stable"] == first["correct"] == 6
    bench.step(2, 3)
    drop = bench.read()
    assert drop["status"] == "DROP" and drop["correct"] == 6 and drop["graded"] == 8
    assert drop["at"] == bench.now
    assert drop["missed_stable"] == sorted(t.id for t in quality.TASKS[2:4])
    assert drop["_auth_mode"] == "native"
    assert drop["_route_hash"] == baseline.stamp("probe", bench.probe.endpoint)["route_hash"]
    assert all(v not in repr(drop) for v in ("vendor-alias", "provider.example", "KYA_MONITOR_KEY_TEST"))
    bench.step()
    assert bench.read()["status"] == "WATCH"
    bench.step()
    snapshot = bench.path.read_bytes()
    assert bench.read()["status"] == "STABLE"
    assert bench.path.read_bytes() == snapshot


def test_distinct_repeated_regressions_and_gaps(bench):
    for _ in range(3):
        bench.step()
    bench.step(0, 1)
    bench.step(0, 1, skip=1)
    assert bench.read()["status"] == "WATCH"
    bench.step(2, 3)
    assert bench.read()["status"] == "WATCH"
    bench.step(4, 5)
    assert bench.read()["status"] == "DROP"
    bench.step(partial=True)
    assert bench.read()["status"] == "INCOMPLETE" and bench.read()["graded"] == 2
    bench.step(4, 5)
    assert bench.read()["status"] == "WATCH"
    bench.step(configured=False)
    assert bench.read()["status"] == "INCOMPLETE"
    bench.step(pending=True)
    assert bench.read()["status"] == "INCOMPLETE"


def test_only_fresh_observations_can_confirm_a_drop(bench):
    for _ in range(3):
        bench.step()
    bench.step(0, 1)
    bench.step(0, 1)
    bench.now += 86400
    assert bench.read(max_age_days=1)["status"] == "WATCH"
    bench.now += 1
    assert bench.read(max_age_days=1)["status"] == "STALE"


def test_weak_reference(bench):
    for _ in range(3):
        bench.step(0, 1, 2)
    assert bench.read()["status"] == "WEAK_REFERENCE"


@pytest.mark.parametrize("change", [{"model": "other"}, {"case": "text.json"}, {"auth": "bearer"}])
def test_refuse_another_config_or_mode(bench, change):
    bench.step()
    with pytest.raises(ValueError):
        bench.read(simulate=False)
    with pytest.raises(ValueError):
        bench.read(now=bench.now - 1)
    with pytest.raises(ValueError):
        bench.read(max_age_days=True)
    bench.config = deepcopy(bench.config)
    bench.config["targets"][0].update(change)
    with pytest.raises(ValueError):
        bench.read()


@pytest.mark.parametrize(
    "change", ["signature", "binding", "task", "type", "ref", "missing", "disjoint", "counter", "time"]
)
def test_reject_inconsistent_benchmarks(bench, change):
    for _ in range(4):
        bench.step()
    with bench.db as db:
        if change == "signature":
            db.execute("UPDATE targets SET signature='private'")
        elif change == "binding":
            db.execute("DELETE FROM bindings")
        elif change == "ref":
            db.execute("UPDATE quality_reference SET payload='{}'")
        elif change == "missing":
            db.execute("DELETE FROM quality_reference")
        elif change == "disjoint":
            ref = json.loads(db.execute("SELECT payload FROM quality_reference").fetchone()[0])
            ref["samples"] = [1, 2, 4]
            db.execute("UPDATE quality_reference SET payload=?", (json.dumps(ref),))
        elif change == "time":
            db.execute("UPDATE samples SET at=? WHERE id=3", (bench.now,))
        else:
            data = json.loads(db.execute("SELECT payload FROM quality WHERE sample=4").fetchone()[0])
            if change == "task":
                data["tasks"]["private"] = data["tasks"].pop(quality.TASKS[0].id)
            elif change == "counter":
                data["correct"] -= 1
            else:
                data["tasks"][quality.TASKS[0].id] = 1
            db.execute("UPDATE quality SET payload=? WHERE sample=4", (json.dumps(data),))
    with pytest.raises(ValueError) as err:
        bench.read()
    assert "private" not in str(err.value)


def test_absent_file_not_created(bench):
    missing = bench.path.with_name("missing.db")
    with pytest.raises(ValueError):
        quality_evidence.read(bench.config, missing, "probe")
    assert not missing.exists()
