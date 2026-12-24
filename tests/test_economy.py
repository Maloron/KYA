"""End-to-end offline evidence, from synthetic calls to read-only statement reconciliation."""

import hashlib
import json
import os
import socket
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import core, economy, live, monitor, monitor_store
from kya.__main__ import main
from kya.monitor_config import parse

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "economy.example.json"
CLOCK = 3600 * 24 * 42
ORIGINAL_POST = live._post


def config(*, scenario="cache.json", api="chat"):
    settings = json.loads(EXAMPLE.read_text())
    target = settings["targets"][int(scenario == "tokens.json")]
    target.update(id="alpha", api=api)
    settings["targets"] = [target]
    return settings


@pytest.fixture
def runner(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network, timer or API")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(live, "_post", forbidden)
    monkeypatch.setattr(os, "environ", {})
    clock = SimpleNamespace(now=CLOCK, sleep=forbidden)
    clock.monotonic = clock.time = lambda: clock.now
    monkeypatch.setattr(monitor, "time", clock)
    file = tmp_path / "settings.json"
    db = tmp_path / "evidence.sqlite"
    for path in ROOT.glob("counts.*.example.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())

    def run(command, *args, doc=None, code=0):
        argv = [command, "--db", str(db), *args]
        if doc is not None:
            file.write_text(json.dumps(doc), encoding="utf-8")
            argv.extend(["--statement" if command == "reconcile" else "--config", str(file)])
        assert main(argv) == code
        out, err = capsys.readouterr()
        for marker in (
            "fixture-key",
            "private-id",
            "KYA_OK",
            "Synthetic counting test",
            " green green",
            " red red",
            "provider.example",
            "KYA_MONITOR_KEY_SAMPLE",
            "private-error",
        ):
            assert marker not in out + err
            if db.exists():
                assert marker.encode() not in db.read_bytes()
        return [json.loads(row) for row in out.splitlines()]

    run.db = db
    run.clock = clock
    return run


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_cache_synthetic_by_phase_and_counters(runner, api):
    doc = config(api=api)
    plan = runner("monitor", doc=doc)[0]
    assert plan["planned_calls"] == 96 and not runner.db.exists()
    result = runner("monitor", "--simulate", doc=doc)[0]
    assert result["outcome"] == "ok" and result["calls"] == 4
    assert result["economics"]["cache_status"] == "reuse"
    assert result["economics"]["priced"] == 4
    report = runner("history", "--tail", "2")[0]["targets"][0]["economics"]
    assert report["cache"]["hits"] == 2 and report["cache"]["valid_usage"] == 4
    assert report["cache"]["hit_rate_pct"] == 50
    assert report["warm"]["hits"] == report["warm"]["successful"] == 2
    assert report["warm"]["read_tokens"] == 8192 and report["warm"]["input_tokens"] == 8256
    assert report["warm"]["read_share_pct"] == pytest.approx(100 * 8192 / 8256)
    assert report["initial"]["hits"] == report["control"]["hits"] == 0
    assert report["latest"]["rows"][0]["stage"] == "first"
    if api == "messages":
        assert report["cache"]["write_tokens"] == 8192
        assert report["expected_usd"] == "0.0225344"


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_reference_deltas_and_no_template_false_positive(runner, api):
    doc = config(scenario="tokens.json", api=api)
    plan = runner("monitor", doc=doc)[0]
    assert plan["targets"][0]["counts"] == [30, 543, 2079, 159]
    res = runner("monitor", "--simulate", doc=doc)[0]
    assert res["calls"] == 3
    audit = res["economics"]["counts"]
    assert audit["input_signal"] == audit["output_signal"] == "no_excess"
    assert [r["delta"] for r in audit["input_steps"]] == [0, 0]
    assert [r["local"] for r in audit["output_checks"]] == [159] * 3


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_same_prefix_and_intervals_with_independent_control(runner, monkeypatch, api):
    doc = config(api=api)
    p = parse(doc).probes[0]
    monkeypatch.setenv(p.endpoint.env, "fixture-key")
    sent = []

    def respond(req, *args, **kwargs):
        body = req.body
        if api == "messages":
            head, tail = body["messages"][0]["content"]
            assert head["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
            assert "cache_control" not in tail
            sent.append(head["text"])
        elif api == "gemini":
            sent.append(body["contents"][0]["parts"][0]["text"].split("\nEnd of sample")[0])
        else:
            sent.append(
                body["messages" if api == "chat" else "input"][0]["content"].split("\nEnd of sample")[0]
            )
        return economy.synthetic(p, req)

    monkeypatch.setattr(live, "_post", respond)
    runner.clock.sleep = lambda seconds: setattr(runner.clock, "now", runner.clock.now + seconds)
    r = runner("monitor", "--send", doc=doc)[0]["economics"]
    assert [x["gap_ms"] for x in r["rows"]] == [None, 2000, 2000, 2000]
    assert sent[0] == sent[1] == sent[2] and sent[3] != sent[0]
    assert all(text.count(" green") == 4096 for text in sent)
    runner.clock.now += 3600
    runner("monitor", "--send", doc=doc)
    assert sent[4] != sent[0]


@pytest.mark.parametrize("case", ["cache.json", "cache.sse"])
def test_explicit_responses_cache_has_one_stable_boundary_and_separate_history(runner, monkeypatch, case):
    doc = config(api="responses")
    target = doc["targets"][0]
    target.update(case=case, model="gpt-6.2-sol", provider_model="deployment")
    before = parse(doc).probes[0]
    target["explicit_cache"] = False
    assert parse(doc).probes[0].signature == before.signature
    target["explicit_cache"] = True
    plan = parse(doc)
    p = plan.probes[0]
    assert plan.plan()["targets"][0]["explicit_cache"] is True
    assert p.signature != before.signature
    monkeypatch.setenv(p.endpoint.env, "fixture-key")
    runner.clock.sleep = lambda seconds: setattr(runner.clock, "now", runner.clock.now + seconds)
    sent = []

    def respond(req, endpoint, key, cap, **kwargs):
        _, payload = live._wire(req, endpoint, cap)
        sent.append(json.loads(payload))
        return economy.synthetic(p, req)

    monkeypatch.setattr(live, "_post", respond)
    report = runner("monitor", "--send", doc=doc)[0]["economics"]
    assert report["explicit_cache"] is True and report["cache_status"] == "reuse"
    assert len(sent) == 4
    heads = []
    for data in sent:
        assert data["prompt_cache_options"] == {"mode": "explicit"}
        assert data["model"] == "deployment"
        head, tail = data["input"]
        assert head["role"] == "developer" and tail["role"] == "user"
        (part,) = head["content"]
        assert part["type"] == "input_text" and part["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert json.dumps(data).count("prompt_cache_breakpoint") == 1
        heads.append(part["text"])
    assert heads[0] == heads[1] == heads[2] and heads[0] != heads[3]
    assert len({data["input"][1]["content"] for data in sent}) == 4


@pytest.mark.parametrize(
    "api,flag",
    [("chat", True), ("gemini", True), ("messages", True), ("responses", 1), ("responses", "false")],
)
def test_explicit_cache_requires_opt_in_on_responses(api, flag):
    doc = config(api=api)
    doc["targets"][0]["explicit_cache"] = flag
    with pytest.raises(ValueError):
        parse(doc)


@pytest.mark.parametrize("api,field", [("chat", "messages"), ("responses", "input")])
@pytest.mark.parametrize("case,model", [("cache.json", "gpt-5.6-sol"), ("cache.sse", "openai/gpt-6-astra")])
def test_gpt_cache_message_boundary_and_cost_on_wire(runner, monkeypatch, api, field, case, model):
    doc = config(api=api)
    doc["targets"][0].update(case=case, model=model, provider_model="deployment-a")
    p = parse(doc).probes[0]
    monkeypatch.setenv(p.endpoint.env, "fixture-key")
    sent = []

    def respond(req, endpoint, key, cap, **kwargs):
        _, payload = live._wire(req, endpoint, cap, include_usage=p.include_usage)
        sent.append(json.loads(payload))
        return economy.synthetic(p, req)

    monkeypatch.setattr(live, "_post", respond)
    runner.clock.sleep = lambda seconds: setattr(runner.clock, "now", runner.clock.now + seconds)
    result = runner("monitor", "--send", doc=doc)[0]
    assert len(sent) == result["calls"] == 4
    for step, body in enumerate(sent, 1):
        head, tail = body[field]
        assert head["role"] == "developer" and head["content"].count(" green") == 4096
        assert tail == {
            "role": "user",
            "content": f"\nEnd of sample. Step {step}. Reply with exactly KYA_OK.",
        }
        assert body["model"] == "deployment-a"
        if api == "responses":
            assert body["store"] is False
    a, b, c, control = [body[field][0] for body in sent]
    assert a == b == c and control != a
    report = runner("history")[0]["targets"][0]["economics"]
    assert report["warm"]["hits"] == 2 and report["control"]["hits"] == 0
    assert report["cache"]["input_tokens"] == 16512 and report["cache"]["read_tokens"] == 8192
    assert report["expected_usd"] == "0.0184384"


@pytest.mark.parametrize("api,field", [("chat", "messages"), ("responses", "input")])
@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-oss-20b", "other/gemini-test"])
def test_legacy_and_compatible_models_keep_one_user_message(api, field, model):
    body = economy._cached(api, model, "sample", 1)
    assert body[field] == [
        {"role": "user", "content": "sample\nEnd of sample. Step 1. Reply with exactly KYA_OK."}
    ]


@pytest.mark.parametrize(
    "api,model,case,changed",
    [
        ("chat", "gpt-5.6-sol", "cache.json", True),
        ("responses", "openai/gpt-6-astra", "cache.sse", True),
        ("chat", "gpt-4.1", "cache.json", False),
        ("responses", "other-model", "cache.sse", False),
        ("messages", "claude-test", "cache.json", False),
        ("chat", "gpt-5.6-sol", "text.sse", False),
    ],
)
def test_only_new_gpt_cache_format_requires_fresh_target_id(runner, api, model, case, changed):
    doc = config(api=api)
    row = doc["targets"][0]
    row.update(case=case, model=model)
    if case == "text.sse":
        row.pop("prefix_words")
        row.pop("gap_sec")
    settings = dict(row, reserve_usd_per_call=20000)
    old = hashlib.sha256(json.dumps(["kya.checks/1", settings, None], sort_keys=True).encode()).hexdigest()
    assert (parse(doc).probes[0].signature != old) is changed
    if changed:
        runner("monitor", "--simulate", doc=doc)
        with closing(sqlite3.connect(runner.db)) as db, db:
            db.execute("UPDATE targets SET signature=? WHERE target=?", (old, row["id"]))
        runner("monitor", "--simulate", doc=doc, code=2)
        row["id"] = "fresh-cache"
        runner("monitor", "--simulate", doc=doc)
        assert runner("history")[0]["daily_calls_reserved"] == 8


def mock_chat(monkeypatch, doc, modify):
    monkeypatch.setenv("KYA_MONITOR_KEY_SAMPLE", "fixture-key")
    p = parse(doc, directory=ROOT).probes[0]

    def respond(req, *args, **kwargs):
        body = json.loads(economy.synthetic(p, req).body)
        body["id"] = f"private-id-{req.turn}"
        modify(req.turn, body)
        return core.Reply(200, "application/json", json.dumps(body))

    monkeypatch.setattr(live, "_post", respond)


def test_overreporting_persists_but_never_turns_into_downtime(runner, monkeypatch):
    doc = config(scenario="tokens.json")

    def inflate(turn, reply):
        usage = reply["usage"]
        usage["prompt_tokens"] += turn * 100
        usage["completion_tokens"] += 30
        usage["total_tokens"] += turn * 100 + 30

    mock_chat(monkeypatch, doc, inflate)
    for count in (1, 2):
        result = runner("monitor", "--send", doc=doc)[0]
        assert result["state"] == "healthy" and result["outcome"] == "ok"
        checks = result["economics"]["counts"]
        assert checks["input_signal"] == checks["output_signal"] == "suspected_excess"
        assert len(result["events"]) == count - 1
        runner.clock.now += 3600
    assert result["events"][0]["state"] == "usage_excess"
    mock_chat(monkeypatch, doc, lambda *a: None)
    for count in (1, 2):
        result = runner("monitor", "--send", doc=doc)[0]
        assert len(result["events"]) == count - 1
        runner.clock.now += 3600
    assert result["events"][0]["state"] == "clear"


def test_hidden_reasoning_and_missing_breakdown(runner, monkeypatch):
    doc = config(scenario="tokens.json")

    def modify(turn, reply):
        u = reply["usage"]
        u["completion_tokens"] += 100
        u["total_tokens"] += 100
        if turn == 1:
            u["completion_tokens_details"]["reasoning_tokens"] = 100
        else:
            del u["completion_tokens_details"]

    mock_chat(monkeypatch, doc, modify)
    row = runner("monitor", "--send", doc=doc)[0]["economics"]
    assert row["counts"]["output_signal"] == "unknown"
    assert len(row["counts"]["output_checks"]) == 1
    assert row["counts"]["output_checks"][0]["delta"] == 0


def test_cache_missing_invalid_or_control_hit(runner, monkeypatch):
    doc = config()
    doc["targets"][0]["gap_sec"] = 0

    def modify(turn, reply):
        if turn == 1:
            del reply["usage"]
        if turn == 2:
            reply["usage"]["prompt_tokens"] = -1
        if turn == 3:
            del reply["usage"]["prompt_tokens_details"]

    mock_chat(monkeypatch, doc, modify)
    row = runner("monitor", "--send", doc=doc)[0]["economics"]
    assert row["signal"] == "invalid_usage" and row["cache_status"] == "unknown"
    assert row["priced"] == 1
    stats = runner("history")[0]["targets"][0]["economics"]
    assert stats["cache"]["successful"] == 4 and stats["cache"]["valid_usage"] == 2
    assert stats["cache"]["invalid_usage"] == stats["cache"]["missing_usage"] == 1
    assert stats["warm"]["hit_rate_pct"] is None
    assert stats["cache"]["lower_bound"]
    runner.clock.now += 3600

    def control_hit(turn, reply):
        if turn == 4:
            reply["usage"]["prompt_tokens_details"]["cached_tokens"] = 3

    mock_chat(monkeypatch, doc, control_hit)
    assert runner("monitor", "--send", doc=doc)[0]["economics"]["cache_status"] == "control_hit"


def test_partial_series_not_retried_and_budget_released(runner, monkeypatch):
    monkeypatch.setenv("KYA_MONITOR_KEY_SAMPLE", "fixture-key")
    monkeypatch.setattr(live, "_post", lambda *a, **k: core.Reply(429, "application/json", "private-error"))
    row = runner("monitor", "--send", doc=config())[0]
    assert row["calls"] == 1 and row["outcome"] == "quota"
    assert row["economics"]["cache_status"] == "unknown"
    assert runner("history")[0]["daily_reserve_usd"] == "0.020000"


def test_reconcile_from_database_and_nonmatching_records(runner, monkeypatch):
    doc = config(scenario="tokens.json")
    mock_chat(monkeypatch, doc, lambda *a: None)
    row = runner("monitor", "--send", doc=doc)[0]
    statement = {
        "target": "alpha",
        "mode": "send",
        "first_sample": row["sample"],
        "last_sample": row["sample"],
        "rows": [
            {"request_id": f"private-id-{i}", "amount_usd": item["expected_usd"]}
            for i, item in enumerate(row["economics"]["rows"], 1)
        ],
    }
    result = runner("reconcile", doc=statement)[0]
    assert result["matched"] == 3 and result["status"] == "match"
    assert result["expected_usd"] == "0.010122" and result["delta_usd"] == "0"
    assert all(len(r["request_hash"]) == 64 for r in result["rows"])
    runner("reconcile", doc=dict(statement, mode="simulate"), code=2)
    runner("reconcile", doc=dict(statement, first_sample=0), code=2)
    runner("reconcile", doc=dict(statement, target="other"), code=2)
    statement["rows"][0]["amount_usd"] = "0.1"
    assert runner("reconcile", doc=statement, code=1)[0]["counts"]["over"] == 1
    statement["rows"].append(statement["rows"][0])
    result = runner("reconcile", doc=statement, code=1)[0]
    assert result["status"] == "incomplete" and result["matched"] == 2
    assert result["counts"]["duplicate_bill"] == 1


def test_migration_of_p0_db_keeps_history_and_budget(runner):
    with closing(sqlite3.connect(runner.db)) as db, db:
        for sql in monitor_store._SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO kya_monitor VALUES ('simulate',1)")
        db.execute("INSERT INTO daily VALUES (42,200,3000000,1,100)")
    assert runner("history")[0]["daily_calls_reserved"] == 1
    runner("monitor", "--simulate", doc=config())
    assert runner("history")[0]["daily_calls_reserved"] == 5
    with closing(sqlite3.connect(runner.db)) as db:
        assert db.execute("SELECT version FROM kya_monitor").fetchone()[0] == 2
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


@pytest.mark.parametrize(
    "bad",
    [
        {"prefix_words": 5},
        {"gap_sec": -1},
        {"gap_sec": True},
        {"tokenizer": {}},
        {"id_source": "Authorization"},
        {"tariff": {"input": 1, "output": "5"}},
        {"case": "tokens.json"},
        {"case": "tool.json"},
    ],
)
def test_bad_plan_cannot_create_db(runner, bad):
    doc = config()
    doc["targets"][0].update(bad)
    runner("monitor", "--simulate", doc=doc, code=2)
    assert not runner.db.exists()


def test_cross_sample_id_reuse_cannot_confirm_two_statements(runner, monkeypatch):
    doc = config(scenario="tokens.json")
    mock_chat(monkeypatch, doc, lambda *a: None)
    for _ in range(2):
        sample = runner("monitor", "--send", doc=doc)[0]
        runner.clock.now += 3600
    billed = [
        {"request_hash": r["request_hash"], "amount_usd": r["expected_usd"]}
        for r in sample["economics"]["rows"]
    ]
    for sid in (1, 2):
        statement = {
            "mode": "send",
            "target": "alpha",
            "first_sample": sid,
            "last_sample": sid,
            "rows": billed,
        }
        result = runner("reconcile", doc=statement, code=1)[0]
        assert result["status"] == "incomplete" and result["counts"]["duplicate_expected"] == 3
        assert result["matched"] == 0 and result["delta_usd"] is None


def test_reconcile_detects_excess_even_if_tariff_matches(runner, monkeypatch):
    doc = config(scenario="tokens.json")

    def inflate(turn, reply):
        usage = reply["usage"]
        usage["completion_tokens"] += 66
        usage["total_tokens"] += 66

    mock_chat(monkeypatch, doc, inflate)
    sample = runner("monitor", "--send", doc=doc)[0]
    billed = [
        {"request_hash": r["request_hash"], "amount_usd": r["expected_usd"]}
        for r in sample["economics"]["rows"]
    ]
    statement = {"mode": "send", "target": "alpha", "first_sample": 1, "last_sample": 1, "rows": billed}
    result = runner("reconcile", doc=statement)[0]
    assert result["status"] == "match" and result["basis"] == "reported_usage"
    assert result["usage_signals"] == {"usage_excess": 1}


def test_wrong_counter_cap_and_changed_digest_fail_before_send(runner):
    doc = config(scenario="tokens.json")
    doc["targets"][0]["max_tokens"] = 158
    runner("monitor", "--simulate", doc=doc, code=2)
    assert not runner.db.exists()
    doc["targets"][0]["max_tokens"] = 256
    runner("monitor", "--simulate", doc=doc)
    reference = runner.db.parent / "counts.o200k.example.json"
    reference.write_text(reference.read_text().replace("2079", "3080"))
    runner("monitor", "--simulate", doc=doc, code=2)


def test_disappearing_usage_resets_previous_clear(runner, monkeypatch):
    doc = config()
    doc["targets"][0]["gap_sec"] = 0
    for missing in (False, True):
        mock_chat(monkeypatch, doc, (lambda i, r: r.pop("usage")) if missing else (lambda *a: None))
        for _ in range(2):
            runner("monitor", "--send", doc=doc)
            runner.clock.now += 3600
        summary = runner("history")[0]["targets"][0]["economics"]
        assert summary["state"] == ("unknown" if missing else "clear")


def test_only_confirmed_side_can_recover(runner, monkeypatch):
    doc = config(scenario="tokens.json")

    def reply(turn, body):
        u = body["usage"]
        u["prompt_tokens"] += excess * turn
        u["total_tokens"] += excess * turn
        del u["completion_tokens_details"]

    mock_chat(monkeypatch, doc, reply)
    for excess in (100, 0):
        for _ in range(2):
            runner("monitor", "--send", doc=doc)
            runner.clock.now += 3600
        summary = runner("history")[0]["targets"][0]["economics"]
        assert summary["state"] == ("excess_input" if excess else "unknown")


def test_small_fake_counters_do_not_count_as_recovery(runner, monkeypatch):
    doc = config(scenario="tokens.json")

    def reply(turn, body):
        body["usage"].update(prompt_tokens=42, completion_tokens=1, total_tokens=43)

    mock_chat(monkeypatch, doc, reply)
    audit = runner("monitor", "--send", doc=doc)[0]["economics"]
    assert audit["counts"]["input_signal"] == audit["counts"]["output_signal"] == "inconsistent"
    assert audit["signal"] == "unknown"


def test_repricing_over_reserve_protects_next_slot(runner):
    doc = config(api="messages")
    doc.update(daily_budget_usd="0.01")
    doc["targets"][0]["reserve_usd_per_call"] = "0.001"
    sample = runner("monitor", "--simulate", doc=doc)[0]
    assert sample["economics"]["reserve_overrun_micros"] > 0
    runner.clock.now += 3600
    assert runner("monitor", "--simulate", doc=doc)[0]["outcome"] == "budget"
    assert runner("history")[0]["daily_calls_reserved"] == 4


def test_incomplete_pricing_coverage_after_worker_crash(runner):
    doc = config(api="messages")
    schedule = parse(doc)
    runner("monitor", "--simulate", doc=doc)
    runner.clock.now += 3600
    with closing(monitor_store.connect(runner.db)) as db:
        storage = monitor_store.Ledger(db)
        assert storage.claim(schedule.probes[0], schedule, runner.clock.now, configured=True)
    for _ in range(2):
        result = runner("history")[0]["targets"][0]["economics"]
        assert result["unconfirmed_runs"] == 1
        assert result["unconfirmed_calls_max"] == 4
        assert result["unconfirmed_reserve_micros"] == 80000
        runner.clock.now += 3600
        runner("monitor", "--simulate", doc=doc)


def test_header_id_preferred_stored_only_as_digest(runner, monkeypatch):
    doc = config(scenario="tokens.json")
    monkeypatch.setenv("KYA_MONITOR_KEY_SAMPLE", "fixture-key")
    p = parse(doc, directory=ROOT).probes[0]
    turn = 0

    class Fake:
        def __init__(self, *args, **kwargs):
            self.status = 200

        def request(self, method, path, body, headers):
            nonlocal turn
            turn += 1
            r = economy.synthetic(p, SimpleNamespace(scenario="tokens.json", turn=turn))
            self.data = r.body.encode()

        def getresponse(self):
            return self

        def getheader(self, name):
            return {"Content-Type": "application/json", "x-request-id": f"private-id-{turn}"}.get(name)

        def read1(self, size):
            data, self.data = self.data[:size], self.data[size:]
            return data

        def close(self):
            pass

    # Restore the real wire function but intercept its connection before any I/O.
    monkeypatch.setattr(live, "_post", ORIGINAL_POST)
    monkeypatch.setattr(live.http.client, "HTTPSConnection", Fake)
    rows = runner("monitor", "--send", doc=doc)[0]["economics"]["rows"]
    assert [r["request_hash"] for r in rows] == [economy.id_hash(f"private-id-{i}") for i in (1, 2, 3)]
    assert {r["id_source"] for r in rows} == {"x-request-id"}


def test_documented_example_matches_external_fixture(runner):
    record = runner("monitor", "--simulate", doc=json.loads(EXAMPLE.read_text()))[0]
    assert record["sample"] == 1
    document = json.loads((ROOT / "statement.example.json").read_text())
    output = runner("reconcile", doc=document)[0]
    assert output["matched"] == 4 and output["billed_usd"] == "0.0225344"
    assert output["delta_usd"] == "0" and output["status"] == "match"
    document["rows"][1]["amount_usd"] = "0.0019232"
    assert runner("reconcile", doc=document, code=1)[0]["delta_usd"] == "0.001"


def test_invalid_usage_recovers_without_optional_thinking_split(runner, monkeypatch):
    doc = config(scenario="tokens.json", api="messages")

    def modify(turn, reply):
        usage = reply["usage"]
        del usage["output_tokens_details"]
        if broken:
            usage["output_tokens"] = 0

    mock_chat(monkeypatch, doc, modify)
    for broken in (True, False):
        for _ in range(2):
            runner("monitor", "--send", doc=doc)
            runner.clock.now += 3600
        summary = runner("history")[0]["targets"][0]["economics"]
        assert summary["state"] == ("invalid_usage" if broken else "unknown")


@pytest.mark.parametrize("api", live.DEFAULTS)
@pytest.mark.parametrize("kind", ["cache", "tokens", "text", "speed"])
def test_sse_audit_simulated_end_to_end(runner, api, kind):
    doc = config(scenario="tokens.json" if kind == "tokens" else "cache.json", api=api)
    target = doc["targets"][0]
    target["case"] = kind + ".sse"
    if kind in ("text", "speed"):
        target.pop("gap_sec")
        target.pop("prefix_words")
    plan = runner("monitor", doc=doc)[0]["targets"][0]
    if api == "chat":
        assert plan["include_usage"] is True
    result = runner("monitor", "--simulate", doc=doc)[0]
    assert result["outcome"] == "ok"
    stats = runner("history")[0]["targets"][0]["economics"]
    audit = stats["latest"]
    assert audit["signal"] == "clear" and audit["complete_usage"]
    assert stats["priced"] == result["calls"] == {"cache": 4, "tokens": 3}.get(kind, 1)
    if kind == "cache":
        assert stats["warm"]["hits"] == 2 and stats["control"]["hits"] == 0
    if kind == "tokens":
        assert audit["counts"]["input_signal"] == audit["counts"]["output_signal"] == "no_excess"
    rows = [{"request_hash": r["request_hash"], "amount_usd": r["expected_usd"]} for r in audit["rows"]]
    bill = {"mode": "simulate", "target": "alpha", "first_sample": 1, "last_sample": 1, "rows": rows}
    assert runner("reconcile", doc=bill)[0]["status"] == "match"


def test_chat_sse_optional_usage_is_not_assumed(runner):
    doc = config()
    doc["targets"][0].update(case="cache.sse", include_usage=False)
    audit = runner("monitor", "--simulate", doc=doc)[0]["economics"]
    assert audit["signal"] == "unknown"
    assert audit["priced"] == 0
    stats = runner("history")[0]["targets"][0]["economics"]
    assert stats["cache"]["missing_usage"] == 4 and stats["cache"]["hits"] is None


@pytest.mark.parametrize("bad", ["truncated", "terminal", "wrong_mime", "trailing"])
def test_sse_failure_does_not_confirm_a_charge(runner, monkeypatch, bad):
    doc = config()
    doc["targets"][0].update(case="cache.sse")
    make = economy.synthetic

    def broken(*args):
        reply = make(*args)
        mime, body = reply.content_type, reply.body
        if bad == "truncated":
            body = body.split("data: [DONE]")[0]
        if bad == "terminal":
            body = body.replace("[DONE]", '{"error":{"message":"private-error"}}')
        if bad == "wrong_mime":
            mime = "application/json"
        if bad == "trailing":
            body += 'data: {"usage":{}}\n\n'
        return core.Reply(200, mime, body.encode())

    monkeypatch.setattr(economy, "synthetic", broken)
    result = runner("monitor", "--simulate", doc=doc)[0]
    assert result["outcome"] == ("contract" if bad == "wrong_mime" else "stream")
    assert result["calls"] == 1
    assert result["economics"]["signal"] == "unknown" and result["economics"]["priced"] == 0
    assert runner("history")[0]["targets"][0]["economics"]["cache"]["successful"] == 0


@pytest.mark.parametrize("reasoning", [None, 0, 40])
def test_messages_reasoning_requires_final_evidence(runner, monkeypatch, reasoning):
    from kya import demo
    from kya.stream import _events

    doc = config(scenario="tokens.json", api="messages")
    doc["targets"][0]["case"] = "tokens.sse"
    doc["targets"][0]["tariff"]["reasoning"] = "1"
    original = economy.synthetic

    def change(*args):
        r = original(*args)
        frames = list(_events(r.body))
        start = frames[0]["message"]["usage"]
        start["output_tokens_details"] = {"thinking_tokens": 0}
        for frame in frames[1:4]:
            frame["index"] = 1
        frames[1:1] = [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": "signed"},
            },
            {"type": "content_block_stop", "index": 0},
        ]
        frames[-2]["usage"] = {"output_tokens": 199}
        if reasoning is not None:
            frames[-2]["usage"]["output_tokens_details"] = {"thinking_tokens": reasoning}
        return core.Reply(200, r.content_type, demo._sse("messages", frames)["sse"])

    monkeypatch.setattr(economy, "synthetic", change)
    audit = runner("monitor", "--simulate", doc=doc)[0]["economics"]
    assert audit["priced"] == (3 if reasoning == 40 else 0)
    assert audit["counts"]["output_signal"] == ("no_excess" if reasoning == 40 else "unknown")
    assert audit["signal"] == {0: "invalid_usage", None: "unknown", 40: "clear"}[reasoning]


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
def test_json_accounting_accepts_only_the_same_encoding_as_the_api_probe(runner, monkeypatch, encoding):
    original = economy.synthetic

    def malformed(*args):
        response = original(*args)
        return core.Reply(response.status, response.content_type, response.body.encode(encoding))

    monkeypatch.setattr(economy, "synthetic", malformed)
    run = runner("monitor", "--simulate", doc=config())[0]
    assert run["reason"] == "malformed_response" and run["economics"]["priced"] == 0
    stats = runner("history")[0]["targets"][0]["economics"]["cache"]
    assert stats["successful"] == stats["valid_usage"] == 0


@pytest.mark.parametrize("case", ["tokens.json", "tokens.sse"])
def test_chat_unofficial_thinking_cannot_confirm_excess_or_reasoning_price(runner, monkeypatch, case):
    from kya import demo
    from kya.stream import _events

    doc = config(scenario="tokens.json")
    target = doc["targets"][0]
    target["case"] = case
    target["tariff"]["reasoning"] = "1"
    original = economy.synthetic

    def conflict(*args):
        reply = original(*args)
        if case == "tokens.sse":
            frames = [frame for frame in _events(reply.body) if frame is not None]
            frames[0]["choices"][0]["delta"]["reasoning_content"] = "private-error"
            usage = frames[-1]["usage"]
        else:
            obj = json.loads(reply.body)
            obj["choices"][0]["message"]["reasoning_content"] = "private-error"
            usage = obj["usage"]
        usage["completion_tokens"] += 40
        usage["total_tokens"] += 40
        raw = demo._sse("chat", frames)["sse"] if case == "tokens.sse" else json.dumps(obj)
        return core.Reply(200, reply.content_type, raw)

    monkeypatch.setattr(economy, "synthetic", conflict)
    audit = runner("monitor", "--simulate", doc=doc)[0]["economics"]
    assert audit["counts"]["output_signal"] == "unknown"
    assert audit["counts"]["input_signal"] == "no_excess"
    assert audit["cost_statuses"] == {"unknown_split": 3}
    assert audit["priced"] == 0 and audit["signal"] == "unknown"


@pytest.mark.parametrize("problem", ["total", "terminal", "none", "reasoning"])
def test_audited_stream_speed_requires_usable_counts(runner, monkeypatch, problem):
    doc = config()
    target = doc["targets"][0]
    target.pop("gap_sec")
    target.pop("prefix_words")
    target["case"] = "speed.sse"
    monkeypatch.setenv("KYA_MONITOR_KEY_SAMPLE", "fixture-key")
    p = parse(doc, directory=ROOT).probes[0]

    def post(req, ep, key, cap, *, timing, timeout):
        body = economy.synthetic(p, req).body
        if problem == "total":
            body = body.replace('"total_tokens": 191', '"total_tokens": 123')
        elif problem == "terminal":
            body = body.replace("[DONE]", '{"error":{"message":"private-error"}}')
        elif problem == "reasoning":
            body = body.replace('"delta": {"content"', '"delta": {"reasoning": "private-error", "content"')
        timing.started = 0
        timing.headers = 0.1
        for i, frame in enumerate(body.split("\n\n"), 1):
            timing._frame("chat", (frame + "\n\n").encode(), i)
        timing.ended = i
        return core.Reply(200, "text/event-stream", body.encode())

    monkeypatch.setattr(live, "_post", post)
    r = runner("monitor", "--send", doc=doc)[0]
    assert r["outcome"] == ("stream" if problem == "terminal" else "ok")
    assert r["ttft_ms"] == 1000 and r["headers_ms"] == 100
    if problem == "none":
        assert r["stream_tps"] == 158 and r["output_tokens"] == 159 and r["tps"] > 0
    elif problem == "reasoning":
        assert r["stream_tps"] is None and r["output_tokens"] == 159 and r["tps"] > 0
        assert r["economics"]["priced"] == 1
    else:
        assert r["stream_tps"] is r["output_tokens"] is r["tps"] is None
        assert r["economics"]["priced"] == 0
