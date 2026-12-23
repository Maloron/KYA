"""Exercise the CLI, scheduler and SQLite ledger. No real sockets, keys or sleeping."""

import hashlib
import json
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

from kya import core, demo, economy_report, live, monitor, monitor_store, notify
from kya.__main__ import main
from kya.monitor_config import parse
from kya.monitor_store import Ledger, connect

START = 86400 * 100
BASE = {
    "id": "test-a",
    "api": "chat",
    "model": "gpt-4.1-mini",
    "interval_sec": 60,
    "reserve_usd_per_call": "0.001",
}
CUSTOM = {"base_url": "https://provider.example/v1", "key_env": "KYA_MONITOR_KEY_TEST"}


def config(*targets, calls=1000, budget="1"):
    return {"targets": list(targets or (BASE,)), "daily_budget_usd": budget, "daily_calls": calls}


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network, webhook, sleep or provider access")

    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(notify, "deliver", forbidden)
    monkeypatch.setattr(live, "_post", forbidden)
    clock = SimpleNamespace(now=START, sleep=forbidden)
    clock.time = lambda: clock.now
    monkeypatch.setattr(monitor, "time", clock)
    return clock


@pytest.fixture
def run(tmp_path, capsys):
    file = tmp_path / "example.json"
    db = tmp_path / "probes one.sqlite"

    def invoke(doc=None, *flags, code=0):
        if doc is None:
            args = ["history", "--db", str(db), *flags]
        else:
            file.write_text(json.dumps(doc), encoding="utf-8")
            args = ["monitor", "--config", str(file), "--db", str(db), *flags]
        assert main(args) == code
        out, err = capsys.readouterr()
        for value in (
            "provider.example",
            "KYA_MONITOR_KEY_TEST",
            "fixture-key",
            "fixture-error",
            "KYA_OK",
            "Reply with exactly",
        ):
            assert value not in out + err
            if db.exists():
                assert value.encode() not in db.read_bytes()
        return [json.loads(row) for row in out.splitlines()]

    invoke.db = db
    return invoke


def test_plan_no_effects(run):
    rows = (BASE | CUSTOM, BASE | {"id": "test-b", "case": "tool.json"})
    plan = run(config(*rows))[0]
    assert not run.db.exists()
    assert plan["planned_calls"] == 4320 and plan["planned_reserve_usd"] == "4.320000"
    assert plan["would_exceed_budget"]
    assert run(config(), "--watch", code=2) == []
    assert run(config(), "--simulate", "--notify", code=2) == []
    assert run(None, code=2) == []
    assert not run.db.exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "sk-sensitive"},
        {"id": "https://provider.example"},
        {"model": "sk-abc"},
        {"secret": "fixture-key"},
        {"key": "fixture-key"},
        {"interval_sec": True},
        {"interval_sec": 0},
        {"utc_offset_sec": -1},
        {"utc_offset_sec": 60},
        {"utc_offset_sec": False},
        {"utc_offset_sec": 0.1},
        {"utc_offset_sec": None},
        {"timeout_sec": 0},
        {"max_tokens": 8193},
        {"base_url": "https://provider.example/v1"},
        CUSTOM | {"key_env": "OPENAI_API_KEY"},
        CUSTOM | {"base_url": "http://provider.example"},
        CUSTOM | {"base_url": "https://example.org?x"},
        {"case": "text.json", "max_ttft_ms": 100},
        {"max_total_ms": False},
        {"case": "usage.json", "max_tokens": 2},
        {"case": "unknown"},
        {"case": "text.json", "include_usage": True},
        {"reserve_usd_per_call": 0.1},
        {"reserve_usd_per_call": "0.0000001"},
        {"reserve_usd_per_call": "0"},
        {"reserve_usd_per_call": "NaN"},
        {"model": "unknown", "matrix": True},
        {"model": "gpt-5.4-pro", "matrix": True},
    ],
)
def test_bad_plan_fails_before_state_or_keys(run, bad):
    run(config(BASE | bad), "--simulate", code=2)
    assert not run.db.exists()


def test_explicit_matrix_and_env_binding(run):
    a = BASE | CUSTOM
    b = a | {"id": "another", "base_url": "https://other.example"}
    run(config(a, b), code=2)
    run(config(a, a), code=2)
    run(config(BASE | {"case": "tool.json"}, calls=1), code=2)
    run(config(BASE, budget="0.0005"), code=2)
    assert (
        run(config(BASE | {"matrix": True, "model": "gpt-5.6-sol", "case": "tool.json"}), "--simulate")[0][
            "outcome"
        ]
        == "ok"
    )


def test_all_apis_simulation_no_keys_modes_and_restart(run, clock):
    rows = [BASE | {"api": api, "id": api} for api in live.DEFAULTS]
    rows.append(BASE | CUSTOM | {"case": "reject_limit.json"})
    doc = config(*rows)
    results = run(doc, "--simulate", "--workers", "3")
    assert len(results) == 5 and all(r["outcome"] == "ok" for r in results)
    assert all(r["ttft_ms"] is None and r["total_ms"] is None for r in results)
    assert run(doc, "--simulate")[0]["next_at"] == START + 60
    run(doc, "--send", code=2)
    run(config(BASE | CUSTOM | {"model": "changed"}), "--simulate", code=2)
    clock.now += 181
    assert {r["missed"] for r in run(doc, "--simulate")} == {2}
    history = run(None, "--target", "chat")[0]
    assert history["mode"] == "simulate" and history["daily_calls_reserved"] == 10
    assert len(history["targets"]) == 1
    chat = history["targets"][0]
    assert chat["samples"] == 4 and chat["outcomes"] == {"ok": 2, "missed": 2}
    assert chat["success_pct"] == 100 and chat["ttft_ms"]["n"] == 0


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("api,name", [("chat", "text.sse"), ("messages", "tool.sse")])
def test_before_tool_format_history_and_restart(run, clock, version, api, name):
    row = BASE | {"api": api, "case": name}
    settings = dict(row, reserve_usd_per_call=1000)
    signature = hashlib.sha256(
        json.dumps(["kya.checks/1", settings, None], sort_keys=True).encode()
    ).hexdigest()
    with closing(connect(run.db)) as db, db:
        for sql in monitor_store._SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO kya_monitor VALUES ('simulate',1)")
        db.execute(
            "INSERT INTO targets(target,signature,model,api,scenario,interval,due) VALUES (?,?,?,?,?,60,?)",
            (row["id"], signature, row["model"], api, name, START + 60),
        )
        db.execute("INSERT INTO daily VALUES (?,1000,1000000,2,2000)", (START // 86400,))
        db.execute(
            "INSERT INTO samples(target,at,outcome,calls,reserve) VALUES (?,?,'ok',2,2000)",
            (row["id"], START),
        )
        if version == 2:
            economy_report.install(db, "simulate")

    before = run(None, "--tail", "2")[0]
    original = before["targets"][0]["latest"]
    assert "tool_input_format" not in original
    with closing(connect(run.db, read_only=True)) as db:
        assert "tool_input_format" not in {r["name"] for r in db.execute("PRAGMA table_info(samples)")}
    assert run(config(row), "--simulate")[0]["next_at"] == START + 60
    assert run(None, "--tail", "2")[0] == before
    clock.now += 60
    result = run(config(row), "--simulate")[0]
    after = run(None, "--tail", "2")[0]
    assert after["daily_calls_reserved"] == 2 + result["calls"]
    old, new = after["targets"][0]["recent"]
    assert old == original
    if api == "messages":
        assert new["tool_input_format"] == result["tool_input_format"] == "object"
    else:
        assert "tool_input_format" not in new and "tool_input_format" not in result


@pytest.mark.parametrize("name", ["tool.sse", "parallel.sse", "refs.sse"])
@pytest.mark.parametrize(
    "opening,form,outcome,calls",
    [("", "missing", "ok", 2), (', "input": null', "invalid", "contract", 1)],
)
def test_monitor_messages_tool_input_format(run, monkeypatch, name, opening, form, outcome, calls):
    original = demo.transport

    def peer(req):
        reply = original(req)
        if req.turn == 1:
            return core.Reply(
                reply.status, reply.content_type, reply.body.replace(', "input": {}', opening)
            )
        return reply

    monkeypatch.setattr(demo, "transport", peer)
    result = run(config(BASE | {"api": "messages", "case": name}), "--simulate")[0]
    target = run(None, "--tail", "1")[0]["targets"][0]
    for row in (result, target["latest"], target["recent"][0]):
        assert row["tool_input_format"] == form
        assert (row["outcome"], row["calls"]) == (outcome, calls)


@pytest.mark.parametrize("api,form", [("messages", "private"), ("chat", "missing")])
def test_untrusted_tool_format_is_never_saved_or_reported(tmp_path, api, form):
    path = tmp_path / "ledger.sqlite"
    schedule = parse(config(BASE | {"api": api, "case": "tool.sse"}))
    (p,) = schedule.probes
    with closing(connect(path)) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate", now=START)
        sid, block, _ = ledger.claim(p, schedule, START, configured=True)
        good = monitor._measure(p, None, START, block)
        with pytest.raises(ValueError):
            ledger.finish(p, sid, dict(good, tool_input_format=form), ended=START)
        assert db.execute("SELECT tool_input_format FROM samples").fetchone()[0] is None
        ledger.finish(p, sid, good, ended=START)
        with db:
            db.execute("UPDATE samples SET tool_input_format=?", (form,))
    with closing(connect(path, read_only=True)) as db, pytest.raises(ValueError) as error:
        Ledger(db).report(START, START, tail=1)
    assert "private" not in str(error.value)


def test_watch_waits_for_due_without_catchup(run, clock):
    def sleep(seconds):
        assert 0 < seconds <= 30
        clock.now += seconds
        if clock.now > START + 61:
            raise KeyboardInterrupt

    clock.sleep = sleep
    rows = run(config(), "--simulate", "--watch", code=130)
    assert [r["at"] for r in rows] == [START, START + 60]


def test_utc_slots_round_up_then_keep_phase_through_late_restarts(run, clock):
    doc = config(BASE | {"utc_offset_sec": 12})
    clock.now = START + 13
    assert run(doc)[0]["targets"][0]["utc_offset_sec"] == 12
    assert run(doc, "--simulate")[0]["next_at"] == START + 72
    clock.now = START + 73
    assert run(doc, "--simulate")[0]["at"] == START + 73
    assert run(doc, "--simulate")[0]["next_at"] == START + 132
    clock.now = START + 193
    assert run(doc, "--simulate")[0]["missed"] == 1
    assert run(doc, "--simulate")[0]["next_at"] == START + 252
    run(config(BASE | {"utc_offset_sec": 13}), "--simulate", code=2)


def test_aligned_first_run_includes_exact_boundary_and_leaves_existing_defaults(run, clock):
    clock.now = START + 12
    doc = config(BASE | {"utc_offset_sec": 12}, BASE | {"id": "test-b"})
    assert "utc_offset_sec" not in run(doc)[0]["targets"][1]
    assert [r["at"] for r in run(doc, "--simulate")] == [START + 12, START + 12]


def test_midnight_slot_absorbs_previous_delay_and_relative_intervals_keep_their_reserve():
    daily = BASE | {"interval_sec": 28_800}
    weekly = BASE | {"case": "quality.json", "interval_sec": 604_800}
    for probe, count, peak in [(daily, 3, 4), (weekly, 8, 16)]:
        regular = parse(config(probe)).plan()
        midnight = parse(config(probe | {"utc_offset_sec": 0})).plan()
        later = parse(config(probe | {"utc_offset_sec": 1})).plan()
        assert regular["planned_calls"] == midnight["planned_calls"] == count
        assert midnight["max_calls_per_day"] == count
        assert later["max_calls_per_day"] == regular["max_calls_per_day"] == peak


@pytest.mark.parametrize("limit", [{"calls": 2}, {"budget": "0.002"}])
def test_reserve_two_turns_before_sending_and_reset_once_per_day(run, clock, limit):
    doc = config(BASE | {"case": "tool.sse"}, **limit)
    assert run(doc, "--simulate")[0]["calls"] == 2
    clock.now += 60
    blocked = run(doc, "--simulate")[0]
    assert blocked["calls"] == 0 and blocked["events"][0]["state"] == "budget"
    clock.now += 60
    assert not run(doc, "--simulate")[0]["events"]
    assert run()[0]["daily_reserve_usd"] == "0.002000"
    clock.now += 86400
    row = run(doc, "--simulate")[0]
    assert row["events"][0]["state"] == "ready" and row["calls"] == 2
    assert run()[0]["daily_calls_reserved"] == 2


def test_concurrent_claim_and_crash_keep_reservation(tmp_path):
    path = tmp_path / "shared.sqlite"
    schedule = parse(config(BASE, BASE | {"id": "test-b"}, calls=1))
    a, b = schedule.probes
    barrier = threading.Barrier(2)

    def start():
        with closing(connect(path)) as db:
            ledger = Ledger(db)
            ledger.initialize(schedule, "simulate")
            barrier.wait(timeout=10)
            return ledger.claim(a, schedule, START, configured=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [pool.submit(start) for _ in range(2)]
        results = [f.result() for f in claims]
    assert results.count(None) == 1
    with closing(connect(path)) as db:
        ledger = Ledger(db)
        assert ledger.claim(b, schedule, START, configured=True)[1] == "budget"
        assert ledger.claim(a, schedule, START + 60, configured=True) is None
        assert ledger.claim(a, schedule, START + 120, configured=True)[1] == "budget"
        assert ledger.report(START + 120, START)["daily_calls_reserved"] == 1
        assert db.execute("SELECT reason FROM samples WHERE id=1").fetchone()[0] == "interrupted"


def test_config_and_redaction_missing_env(run, clock, monkeypatch):
    doc = config(BASE | CUSTOM)
    row = run(doc, "--send")[0]
    assert row["outcome"] == "config" and row["calls"] == 0
    assert run()[0]["daily_reserve_usd"] == "0.000000"
    clock.now += 60
    monkeypatch.setenv(CUSTOM["key_env"], "fixture-key")

    def fail(*args, **kwargs):
        raise OSError("fixture-key fixture-error")

    monkeypatch.setattr(live, "_post", fail)
    row = run(doc, "--send")[0]
    assert row["outcome"] == "network" and row["events"][0]["state"] == "ready"


def test_utc_boundary_between_turns(run, clock, monkeypatch):
    clock.now += 86399
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")

    def first(req, *args, **kwargs):
        assert req.turn == 1
        clock.now += 2
        return demo.transport(req)

    monkeypatch.setattr(live, "_post", first)
    data = run(config(BASE | {"case": "tool.json"}), "--send")[0]
    assert data["calls"] == 1 and data["outcome"] == "unknown"
    assert run()[0]["daily_calls_reserved"] == 0


@pytest.mark.parametrize(
    "status,outcome",
    [
        (400, "request"),
        (401, "access"),
        (402, "quota"),
        (403, "access"),
        (404, "request"),
        (408, "timeout"),
        (429, "quota"),
        (503, "upstream"),
    ],
)
def test_http_outcomes_return_unspent_turns(run, monkeypatch, status, outcome):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(live, "_post", lambda *a, **k: core.Reply(status, "application/json", "{}"))
    result = run(config(BASE | {"case": "tool.json"}), "--send")[0]
    assert result["outcome"] == outcome and result["calls"] == 1 and result["http"] == status
    assert run()[0]["daily_calls_reserved"] == 1


def test_extended_incident_frozen_reference_restart_and_recovery(run, clock, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("KYA_MONITOR_WEBHOOK", "https://provider.example/notify")
    events = []
    monkeypatch.setattr(notify, "deliver", lambda e: events.append(e["state"]) or False)

    def timed(req, *args, timing, **kwargs):
        timing.started, timing.headers, timing.first = 0, 0.01, 0.02
        timing.ended, timing.tokens = duration, 10
        return demo.transport(req)

    monkeypatch.setattr(live, "_post", timed)
    for duration in [0.1] * 8 + [1.0] * 25 + [0.1] * 2:
        run(config(), "--send", "--notify")
        clock.now += 60
    assert events == ["slow_total", "healthy"]
    report = run()[0]
    assert [e["delivery"] for e in report["events"]] == ["failed", "failed"]
    stats = report["targets"][0]
    assert stats["passed"] == 35 and stats["total_ms"]["p95"] == 1000
    assert stats["ttft_ms"]["p50"] == 20 and stats["tps"]["p50"] == 10

    # A previous incident must not raise the normal threshold after recovery.
    duration = 1.0
    for _ in range(2):
        run(config(), "--send", "--notify")
        clock.now += 60
    assert events[-1] == "slow_total"


def test_repeated_timeouts_slower_than_schedule_still_alert(run, clock, monkeypatch):
    def delayed(*args, **kwargs):
        clock.now += 20
        raise TimeoutError

    monkeypatch.setattr(live, "_post", delayed)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    doc = config(BASE | {"interval_sec": 5, "timeout_sec": 20})
    for _ in range(3):
        run(doc, "--send")
    status = run()[0]
    assert [e["state"] for e in status["events"]] == ["unavailable"]
    stats = status["targets"][0]
    assert stats["outcomes"] == {"missed": 6, "timeout": 3}
    assert stats["availability_pct"] == 0


def test_true_downtime_breaks_streak(run, clock, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(live, "_post", lambda *a, **k: core.Reply(502, "application/json", "{}"))
    run(config(), "--send")
    clock.now += 300
    run(config(), "--send")
    assert run()[0]["events"] == []
    clock.now += 60
    assert run(config(), "--send")[0]["state"] == "unavailable"


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_empty_stream_and_terminal_error_affect_availability(run, clock, monkeypatch, api):
    monkeypatch.setenv(live.DEFAULTS[api][1], "fixture-key")
    doc = config(BASE | {"api": api})
    monkeypatch.setattr(live, "_post", lambda req, *a, **k: demo.transport(req))
    run(doc, "--send")
    for body in ("", 'event: error\ndata: {"type":"error"}\n\n'):
        clock.now += 60
        monkeypatch.setattr(
            live, "_post", lambda *a, body=body, **k: core.Reply(200, "text/event-stream", body)
        )
        assert run(doc, "--send")[0]["outcome"] == "stream"
    stats = run()[0]["targets"][0]
    assert stats["availability_n"] == 3 and stats["availability_pct"] == pytest.approx(100 / 3)
    assert stats["state"] == "unavailable"


def test_expected_rejection_is_not_availability(run):
    run(config(BASE | {"case": "reject_limit.json"}), "--simulate")
    stats = run()[0]["targets"][0]
    assert stats["passed"] == 1 and stats["availability_pct"] is None


def test_shared_database_refuses_changed_caps_reserves_and_origins(run, clock):
    run(config(BASE | CUSTOM), "--simulate")
    clock.now += 60
    run(config(BASE | CUSTOM, calls=2000), "--simulate", code=2)
    run(config(BASE | CUSTOM, budget="2"), "--simulate", code=2)
    run(config(BASE | CUSTOM | {"reserve_usd_per_call": "0.1"}), "--simulate", code=2)
    run(
        config(BASE | CUSTOM | {"id": "test-c", "base_url": "https://different.example"}),
        "--simulate",
        code=2,
    )
    assert run()[0]["daily_calls_reserved"] == 1
    clock.now += 86400
    assert run(config(BASE | CUSTOM, calls=2), "--simulate")[0]["outcome"] == "ok"


def test_lost_race_does_not_skip_other_due_targets(run, monkeypatch):
    claim = Ledger.claim

    def race(self, p, *args, **kwargs):
        result = claim(self, p, *args, **kwargs)
        return None if p.name == "test-a" else result

    monkeypatch.setattr(Ledger, "claim", race)
    rows = run(config(BASE, BASE | {"id": "test-b"}), "--simulate")
    assert [r["target"] for r in rows] == ["test-b"]


@pytest.mark.parametrize("output", [0, None, 100000, 10])
def test_multiturn_total_and_missing_or_impossible_usage(run, clock, monkeypatch, output):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")

    def exchange(req, *args, timing, **kwargs):
        timing.started, timing.headers, timing.first = 0, 0.01, 0.02
        timing.ended, timing.tokens = (0.05, 10) if req.turn == 1 else (60, output)
        return demo.transport(req)

    monkeypatch.setattr(live, "_post", exchange)
    for _ in range(2):
        row = run(config(BASE | {"case": "tool.sse", "max_total_ms": 250}), "--send")[0]
        clock.now += 60
    assert row["state"] == "slow_total" and row["total_ms"] == 60050 and row["ttft_ms"] == 20
    assert row["output_tokens"] == (20 if output == 10 else None)
    if output != 10:
        assert row["tps"] is None


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_speed_works_offline_without_inventing_metrics(run, api):
    row = run(config(BASE | {"case": "speed.sse", "api": api}), "--simulate")[0]
    assert row["outcome"] == "ok" and row["stream_tps"] is None


def test_speed_probe_calculates_only_visible_tokens(run, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")

    def exchange(req, *args, timing, **kwargs):
        timing.started, timing.headers, timing.ended = 0, 0.1, 4
        timing.first, timing.last_text = 1, 3
        timing.tokens, timing.visible_tokens = 200, 161
        raw = demo._text("chat", monitor.SPEED_TEXT, True)["sse"]
        return core.Reply(200, "text/event-stream", raw)

    monkeypatch.setattr(live, "_post", exchange)
    row = run(config(BASE | {"case": "speed.sse"}), "--send")[0]
    assert row["stream_tps"] == 80 and row["tps"] == 50
    assert run()[0]["targets"][0]["stream_tps"]["p50"] == 80


def test_lag_alert_is_separate_from_provider_and_recovers(run, clock):
    run(config(), "--simulate")
    for _ in range(2):
        clock.now += 3 * 60
        row = run(config(), "--simulate")[0]
    assert row["events"][0]["state"] == "lagging"
    assert row["state"] == "healthy"
    clock.now += 60
    assert run(config(), "--simulate")[0]["events"][0]["state"] == "ready"


def test_history_tail_and_limits(run, clock):
    for _ in range(3):
        run(config(), "--simulate")
        clock.now += 60
    report = run(None, "--tail", "2")[0]
    assert report["daily_budget_usd"] == "1.000000" and report["daily_calls_limit"] == 1000
    stats = report["targets"][0]
    assert [row["at"] for row in stats["recent"]] == [START + 60, START + 120]
    assert stats["passed"] == 3 and stats["latest"] == stats["recent"][-1]
    run(None, "--tail", "1001", code=2)
