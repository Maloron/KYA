"""On-disk recovery and accounting across independent SQLite connections."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager

import pytest

from kya import core, monitor, monitor_store, quality
from kya.monitor_config import parse
from kya.monitor_store import Ledger, connect

MIDNIGHT = 42 * 86400
TARGET = {"api": "chat", "model": "sample", "interval_sec": 600, "reserve_usd_per_call": "0.001"}
QUALITY = TARGET | {"case": "quality.sse"}


def plan(*targets):
    return parse({"daily_calls": 16, "daily_budget_usd": "0.008", "targets": list(targets)})


@contextmanager
def opened(path, schedule):
    with closing(connect(path)) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")
        yield ledger


def run_slot(ledger, schedule, probe, now):
    claim = ledger.claim(probe, schedule, now, configured=True)
    if claim is None:
        return "busy"
    sid, block, _ = claim
    result = monitor._measure(probe, None, now, block, sid)
    return ledger.finish(probe, sid, result, ended=now)["outcome"]


@pytest.mark.parametrize("same_slot", [True, False])
def test_racing_restarts_keep_interrupted_series_out_of_reference(tmp_path, same_slot):
    path = tmp_path / "restart.sqlite"
    schedule = plan(dict(QUALITY, id="alpha"), dict(QUALITY, id="beta"))
    a, b = schedule.probes
    before = MIDNIGHT - a.interval
    with opened(path, schedule) as ledger:
        # Lose the worker after the reservation commits, before it returns any result.
        abandoned, _, _ = ledger.claim(a, schedule, before, configured=True)

    barrier = threading.Barrier(2)

    def restart(probe):
        with opened(path, schedule) as ledger:
            assert ledger.claim(a, schedule, MIDNIGHT - 1, configured=True) is None
            barrier.wait(timeout=10)
            return run_slot(ledger, schedule, probe, MIDNIGHT)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(pool.map(restart, (a, a if same_slot else b)))
    assert outcomes == ["busy" if same_slot else "budget", "ok"]

    with opened(path, schedule) as ledger:
        late = monitor._measure(a, None, before, None, abandoned)
        with pytest.raises(ValueError):
            ledger.finish(a, abandoned, late, ended=MIDNIGHT + 1)
        report = ledger.report(MIDNIGHT, before, tail=2)
        alpha, beta = report["targets"]
        assert alpha["recent"][0]["reason"] == "interrupted"
        assert alpha["quality"]["unconfirmed_runs"] == 1
        assert sum(t["quality"]["complete_runs"] for t in (alpha, beta)) == 1
        assert abandoned not in alpha["quality"]["reference"]["samples"]
        for day in (report, ledger.report(before, before)):
            assert day["daily_calls_reserved"] == 8 and day["daily_reserve_usd"] == "0.008000"


def test_late_partial_finish_releases_only_original_day_once(tmp_path, monkeypatch):
    path = tmp_path / "partial.sqlite"
    schedule = plan(dict(QUALITY, id="alpha"), dict(QUALITY, id="beta"))
    a, b = schedule.probes
    monkeypatch.setattr(quality, "simulated", lambda request: core.Reply(429, "application/json", "{}"))
    with opened(path, schedule) as first, opened(path, schedule) as second:
        sid, _, _ = first.claim(a, schedule, MIDNIGHT - 1, configured=True)
        assert second.claim(b, schedule, MIDNIGHT, configured=True)[1] is None
        result = monitor._measure(a, None, MIDNIGHT - 1, None, sid)
        assert result["calls"] == 1 and result["outcome"] == "quota"
        first.finish(a, sid, result, ended=MIDNIGHT + 1)
        with pytest.raises(ValueError):
            second.finish(a, sid, result, ended=MIDNIGHT + 2)
    with closing(connect(path, read_only=True)) as db:
        rows = db.execute("SELECT day,calls,reserve FROM daily ORDER BY day")
        assert [tuple(row) for row in rows] == [(41, 1, 1000), (42, 8, 8000)]


def test_quality_extension_preserves_existing_history_and_billing(tmp_path):
    path = tmp_path / "previous.sqlite"
    with closing(connect(path)) as db, db:
        for sql in monitor_store._SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO kya_monitor VALUES ('simulate',1)")
        db.execute("INSERT INTO targets(target,signature,scenario) VALUES ('old','v1','text.json')")
        db.execute("INSERT INTO daily VALUES (0,16,8000,1,1000)")
        db.execute("INSERT INTO samples(target,at,outcome,calls,reserve) VALUES ('old',1,'ok',1,1000)")
    with closing(connect(path, read_only=True)) as db:
        original = Ledger(db).report(1, 0, "old")

    tariff = {"input": "1", "output": "2", "read": "0.1"}
    billing = plan(dict(TARGET, id="cache", case="cache.json", tariff=tariff))
    with opened(path, billing) as ledger:
        assert run_slot(ledger, billing, billing.probes[0], 86400) == "ok"
        priced = ledger.report(86400, 86400, "cache")
        assert priced["targets"][0]["economics"]["priced"] == 4
        ids = ledger.db.execute("SELECT * FROM request_ids ORDER BY digest").fetchall()
        assert len(ids) == 4

    schedule = plan(dict(QUALITY, id="quality"))
    with opened(path, schedule) as ledger:
        assert run_slot(ledger, schedule, schedule.probes[0], MIDNIGHT) == "ok"
        assert ledger.report(1, 0, "old") == original
        assert ledger.report(86400, 86400, "cache") == priced
        assert ledger.db.execute("SELECT * FROM request_ids ORDER BY digest").fetchall() == ids
        assert ledger.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not ledger.db.execute("PRAGMA foreign_key_check").fetchall()
