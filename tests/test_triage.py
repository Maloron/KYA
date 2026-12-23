"""An alert for a feature must not disqualify unrelated methods or accounts."""

import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import monitor, triage
from kya.__main__ import main
from kya.monitor_config import parse
from kya.monitor_store import Ledger, connect

ROOT = Path(__file__).resolve().parents[1]
NOW = 10 * 86400
TEXT = {
    "id": "text",
    "api": "chat",
    "model": "sample",
    "case": "text.sse",
    "base_url": "https://provider.example/v1",
    "key_env": "KYA_MONITOR_KEY_SAMPLE",
    "interval_sec": 60,
    "reserve_usd_per_call": "0.001",
}
TOOL = dict(TEXT, id="tool", case="tool.sse")


def config(*probes):
    return {"daily_budget_usd": "1", "daily_calls": 100, "targets": list(probes)}


def slot(ledger, schedule, p, now, outcome="ok", **attributes):
    sid, block, _ = ledger.claim(p, schedule, now, configured=True)
    data = monitor._measure(p, None, now, block, sid)
    data.update(outcome=outcome, reason="private-debug", **attributes)
    return ledger.finish(p, sid, data, ended=now)


def test_triage_cli_does_not_modify_journal_or_disclose_diagnostics(tmp_path, monkeypatch, capsys):
    db = tmp_path / "demo.sqlite"
    file = tmp_path / "demo.json"
    cfg = config(TEXT, TOOL)
    file.write_text(json.dumps(cfg))
    cmd = ["triage", "--config", str(file), "--db", str(db)]
    assert main(cmd) == 2 and not db.exists()
    capsys.readouterr()
    schedule = parse(cfg)
    a, b = schedule.probes
    with closing(connect(db)) as conn:
        ledger = Ledger(conn)
        ledger.initialize(schedule, "simulate")
        for t in (NOW, NOW + 60):
            slot(ledger, schedule, b, t, "contract")
            slot(ledger, schedule, a, t)
    monkeypatch.setattr(monitor, "time", SimpleNamespace(time=lambda: NOW + 60))
    previous = db.read_bytes()
    assert main(cmd) == 1
    out = capsys.readouterr().out
    assert not any(
        word in out
        for word in ("private-debug", "provider.example", "KYA_MONITOR_KEY", "KYA_OK", "lookup_order")
    )
    report = json.loads(out)
    assert report["mode"] == "simulate" and report["attention"] == 1
    assert report["counts"] == {"OK": 1, "INCIDENT": 1}
    item = report["targets"][1]
    assert item["incidents"] == [{"state": "contract", "event": 1, "confirmed_at": NOW + 60}]
    assert item["text_controls"] == [{"target": "text", "sample": 4, "at": NOW + 60}]
    assert len(item["recent"]) == 2
    assert previous == db.read_bytes()
    file.write_text(json.dumps(config(TEXT, dict(TOOL, model="changed"))))
    assert main(cmd) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"case": "text.json"},
        {"key_env": "KYA_MONITOR_KEY_ANOTHER"},
        {"model": "alternative"},
        {"provider_model": "alternative"},
        {"base_url": "https://provider.example/v2"},
        {"api": "responses"},
        {"stream_profile": "litellm"},
        {"include_usage": True},
        {"max_tokens": 8192},
        {"timeout_sec": 1},
    ],
)
def test_control_must_match_binding(tmp_path, change):
    schedule = parse(config(dict(TEXT, **change), TOOL))
    a, b = schedule.probes
    with closing(connect(tmp_path / "probe.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")
        for now in (NOW, NOW + 60):
            slot(ledger, schedule, a, now)
            slot(ledger, schedule, b, now, "request")
        assert not triage.review(db, schedule, now)["targets"][1]["text_controls"]


def test_interrupted_worker_and_unconfirmed_sample(tmp_path):
    schedule = parse(config(TEXT))
    (a,) = schedule.probes
    with closing(connect(tmp_path / "probe.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")

        def item(at):
            return triage.review(db, schedule, at)["targets"][0]

        assert item(NOW)["watch"] == ["no_data"]
        slot(ledger, schedule, a, NOW)
        ledger.claim(a, schedule, NOW + 60, configured=True)
        assert item(NOW + 70)["pending"] and item(NOW + 70)["status"] == "OK"
        assert item(NOW + 150)["blocked"] == ["stalled"]
        assert item(NOW + 150)["status"] == "BLIND"
        assert len(item(NOW + 150)["recent"]) == 1


def test_late_health_is_not_current_and_recovery_requires_two_successes(tmp_path):
    schedule = parse(config(TEXT, TOOL))
    a, b = schedule.probes
    with closing(connect(tmp_path / "probe.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")
        slot(ledger, schedule, a, NOW)
        for i, outcome in enumerate(("timeout", "timeout", "ok", "ok")):
            now = NOW + i * 60
            slot(ledger, schedule, b, now, outcome)
            item = triage.review(db, schedule, now)["targets"][1]
            assert item["status"] == ("CHECK", "INCIDENT", "INCIDENT", "OK")[i]
            assert not item["text_controls"]
        assert triage.review(db, schedule, now)["targets"][0]["blocked"] == ["overdue"]


def test_threshold_and_stale_incident(tmp_path):
    schedule = parse(config(dict(TEXT, max_ttft_ms=500)))
    (a,) = schedule.probes
    with closing(connect(tmp_path / "probe.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "send")
        for i in range(2):
            now = NOW + 60 * i
            slot(ledger, schedule, a, now, ttft_ms=501, total_ms=800)
            item = triage.review(db, schedule, now)["targets"][0]
            assert item["status"] == ("CHECK", "INCIDENT")[i]
            assert item["watch"] == ["slow_ttft"]
        stale = triage.review(db, schedule, now + 121)["targets"][0]
        assert stale["blocked"] == ["overdue"] and stale["incidents"][0]["state"] == "slow_ttft"


@pytest.mark.parametrize("name", ["quality", "economy"])
def test_audit_state_is_separate_from_reachability(tmp_path, name):
    doc = json.loads((ROOT / f"{name}.example.json").read_text())
    doc["targets"] = doc["targets"][:1]
    doc["targets"][0]["reserve_usd_per_call"] = "0.000001"
    schedule = parse(doc)
    (a,) = schedule.probes
    with closing(connect(tmp_path / "probe.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")
        slot(ledger, schedule, a, NOW)
        item = triage.review(db, schedule, NOW)["targets"][0]
        assert item["watch"] == (["check_quality"] if name == "quality" else ["over_reserve"])
        assert not item["incidents"] and not item["blocked"]
        if name == "economy":
            slot(ledger, schedule, a, NOW + a.interval, "quota")
            item = triage.review(db, schedule, NOW + a.interval)["targets"][0]
            assert "over_reserve" in item["watch"] and "quota" in item["watch"]


def test_missing_timing_and_changed_daily_limit(tmp_path):
    schedule = parse(config(TEXT))
    with closing(connect(tmp_path / "probe.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "send")
        slot(ledger, schedule, schedule.probes[0], NOW)
        item = triage.review(db, schedule, NOW)["targets"][0]
        assert item["status"] == "CHECK" and "missing_timing" in item["watch"]
        with pytest.raises(ValueError):
            triage.review(db, parse(dict(config(TEXT), daily_calls=99)), NOW)


@pytest.mark.parametrize(
    "column,value",
    [
        ("outcome", "private-outcome"),
        ("http", "private-status"),
        ("http", 429),
        ("calls", 0),
        ("ttft_ms", "private-timing"),
        ("stream_tps", float("inf")),
        ("total_ms", -2),
    ],
)
def test_untrusted_previous_sample_never_reaches_output(tmp_path, monkeypatch, capsys, column, value):
    db_path, cfg_path = tmp_path / "monitor.db", tmp_path / "schedule.json"
    cfg = config(TEXT)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    schedule = parse(cfg)
    with closing(connect(db_path)) as db, db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")
        for at in (NOW, NOW + 60):
            slot(ledger, schedule, schedule.probes[0], at)
        db.execute(f"UPDATE samples SET {column}=? WHERE id=1", (value,))
    monkeypatch.setattr(monitor, "time", SimpleNamespace(time=lambda: NOW + 60))
    assert main(["triage", "--config", str(cfg_path), "--db", str(db_path)]) == 2
    out = capsys.readouterr()
    assert not out.out and "private" not in out.err


def test_expected_rejection_is_a_legitimate_success(tmp_path):
    schedule = parse(config(dict(TEXT, case="reject_limit.json")))
    with closing(connect(tmp_path / "monitor.db")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate")
        slot(ledger, schedule, schedule.probes[0], NOW)
        item = triage.review(db, schedule, NOW)["targets"][0]
        assert item["status"] == "OK" and item["recent"][0]["http"] in (400, 422)
