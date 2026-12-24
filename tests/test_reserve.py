"""Reproduce budget risk in a synthetic ledger, including incomplete and unpriced series."""

import json
import socket
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import billing, core, economy, live, monitor, monitor_store, reserve
from kya.__main__ import main
from kya.monitor_config import parse
from kya.monitor_store import Ledger, connect

ROOT = Path(__file__).resolve().parents[1]
MIDNIGHT = 42 * 86400


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_legacy_price_is_checked_but_not_recommended_for_unknown_writes(api):
    tariff = {"input": "2", "read": "1", "write": "3", "output": "4"}
    p = SimpleNamespace(
        target=SimpleNamespace(api=api),
        case=SimpleNamespace(name="text.json", calls=1),
        audit=SimpleNamespace(tariff=tariff),
        tokens=32,
        reserve=1000,
    )
    row = {
        "stage": "single",
        "success": True,
        "http": 200,
        "usage_status": "ok",
        "input_tokens": 9,
        "output_tokens": 4,
        "read_tokens": 0,
        "write_tokens": None,
        "reasoning_tokens": 0,
        "tool_tokens": 0,
        "cost_status": "ok",
        "expected_usd": "0.000034",
    }
    legacy = {
        "tariff": tariff,
        "attempts": 1,
        "rows": [row],
        "priced": 1,
        "expected_usd": row["expected_usd"],
        "reserve_overrun_micros": 0,
    }
    result = reserve.checked_observations(p, legacy, 1)
    assert result[0]["cost_status"] == "unknown_split" and result[0]["expected_usd"] is None
    assert row["cost_status"] == "ok"
    with pytest.raises(ValueError):
        reserve.checked_observations(p, dict(legacy, cache_write_accounting=True), 1)
    row.update(write_tokens=6, expected_usd="0.00004")
    current = dict(legacy, cache_write_accounting=True, expected_usd=row["expected_usd"])
    assert reserve.checked_observations(p, current, 1) == [row]
    del tariff["read"]
    row.update(write_tokens=None, read_tokens=1, cost_status="missing_rate", expected_usd=None)
    legacy.update(priced=0, expected_usd=None)
    assert reserve.checked_observations(p, legacy, 1)[0]["cost_status"] == "unknown_split"


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(live, "_post", forbidden)
    clock = SimpleNamespace(now=MIDNIGHT)
    clock.time = lambda: clock.now
    clock.monotonic = clock.time
    monkeypatch.setattr(monitor, "time", clock)
    doc = json.loads((ROOT / "economy.example.json").read_text(encoding="utf-8"))
    cfg = tmp_path / "private-plan.json"
    db = tmp_path / "private-ledger.sqlite"
    token_file = "counts.o200k.example.json"
    (tmp_path / token_file).write_bytes((ROOT / token_file).read_bytes())

    def cli(*, simulate=False, hours=24, code=0):
        cfg.write_text(json.dumps(doc), encoding="utf-8")
        before = db.read_bytes() if db.exists() else None
        args = ["monitor", "--simulate"] if simulate else ["reserve", "--hours", str(hours)]
        assert main([*args, "--config", str(cfg), "--db", str(db)]) == code
        out, err = capsys.readouterr()
        if not simulate:
            assert (db.read_bytes() if db.exists() else None) == before
            assert json.loads(cfg.read_text(encoding="utf-8")) == doc
            for marker in (
                "provider.example",
                "KYA_MONITOR_KEY_SAMPLE",
                "sample-messages-model",
                "private-",
                "request_hash",
                "KYA_OK",
                token_file,
            ):
                assert marker not in out + err
        if not simulate and not code:
            return json.loads(out)

    return SimpleNamespace(doc=doc, cfg=cfg, db=db, cli=cli, clock=clock, cache=doc["targets"][0])


def test_costly_stage_breaks_an_otherwise_safe_shared_plan(lab):
    lab.doc["daily_budget_usd"] = "1.70"
    lab.cache["reserve_usd_per_call"] = "0.009"
    lab.cli(simulate=True)
    report = lab.cli()
    assert report["mode"] == "simulate" and report["margin_pct"] == 20
    assert report["plan"]["planned_reserve_usd"] == "1.584000"
    assert not report["plan"]["could_exceed_budget"]
    cache, tokens = report["targets"]
    assert cache["coverage"] == "complete" and cache["complete_priced_runs"] == cache["runs"] == 1
    assert cache["reserved_calls"] == cache["priced_calls"] == 4
    assert cache["peak_usd"] == cache["complete_peak_usd"] == "0.010344"
    assert cache["suggested_reserve_usd_per_call"] == "0.012413"
    assert cache["additional_per_day_usd"] == "0.327648"
    assert cache["alerts"] == ["reserve_overrun", "increase_reserve"]
    assert cache["overrun_runs"] == 1 and cache["overrun_calls"] == 2
    assert cache["overrun_guard_usd"] == "0.002688"
    assert cache["last_overrun"] == {"sample": 1, "at": MIDNIGHT}
    assert tokens["suggested_reserve_usd_per_call"] == tokens["reserve_usd_per_call"] == "0.010000"
    assert not tokens["alerts"]
    projected = report["projection"]
    assert projected["fully_priced"] and projected["would_exceed_budget"]
    assert projected["planned_reserve_usd"] == "1.911648" and projected["shortfall_usd"] == "0.211648"
    assert projected["max_reserve_usd"] == "1.991300" and projected["max_shortfall_usd"] == "0.291300"
    assert report["today"]["remaining_usd"] == "1.631312"
    # Reservations outside the selected schedule still consume today's shared budget.
    lab.doc["targets"] = [lab.cache]
    assert lab.cli()["today"] == report["today"]


def test_window_has_exact_cut_and_daily_counters_roll_over_independently(lab):
    lab.clock.now -= 3600
    lab.cli(simulate=True)
    lab.clock.now += 3599
    assert lab.cli(hours=1)["targets"][0]["runs"] == 1
    lab.clock.now += 1
    report = lab.cli(hours=1)
    assert report["targets"][0]["coverage"] == "no_history"
    assert report["targets"][0]["suggested_reserve_usd_per_call"] is None
    assert not report["projection"]["fully_priced"]
    assert report["today"]["remaining_usd"] == "3.000000"
    assert lab.cli(hours=2)["targets"][0]["runs"] == 1


def test_delayed_slot_can_hit_call_limit_without_money_shortfall(lab):
    lab.doc["daily_calls"] = 168
    lab.cli(simulate=True)
    result = lab.cli()["projection"]
    assert not result["would_exceed_budget"] and result["could_exceed_budget"]
    assert result["call_shortfall"] == 0 and result["max_call_shortfall"] == 7
    assert result["shortfall_usd"] == result["max_shortfall_usd"] == "0.000000"


def test_projection_preserves_weekday_limits_after_repricing_a_daily_probe(lab):
    lab.cache.update(reserve_usd_per_call="0.009", interval_sec=86400, utc_offset_sec=0)
    batch = {
        "api": "chat",
        "model": "sample",
        "case": "quality.json",
        "interval_sec": 604800,
        "reserve_usd_per_call": "0.001",
    }
    lab.doc.update(
        daily_budget_usd="0.06",
        targets=[
            lab.cache,
            batch | {"id": "a", "utc_offset_sec": 14400},
            batch | {"id": "b", "utc_offset_sec": 86400 + 14400},
        ],
    )
    lab.cli(simulate=True)
    report = lab.cli()
    assert report["plan"]["planned_reserve_usd"] == "0.044000"
    result = report["projection"]
    # Four repriced cache calls plus one weekly batch, or three batches with delays.
    assert result["planned_reserve_usd"] == "0.057652" and result["shortfall_usd"] == "0.000000"
    assert result["max_reserve_usd"] == "0.073652" and result["max_shortfall_usd"] == "0.013652"
    assert not result["would_exceed_budget"] and result["could_exceed_budget"]


def test_incomplete_costly_call_cannot_support_a_suggestion(lab, monkeypatch):
    lab.doc["targets"] = [lab.cache]
    original = economy.synthetic

    def partial(p, request, sample=None):
        if request.turn == 2:
            return core.Reply(429, "application/json", "{}")
        body = json.loads(original(p, request, sample).body)
        body["usage"]["input_tokens"] += 20000
        return core.Reply(200, "application/json", json.dumps(body))

    monkeypatch.setattr(economy, "synthetic", partial)
    lab.cli(simulate=True)
    t = lab.cli()["targets"][0]
    assert t["coverage"] == "no_complete_runs" and t["complete_priced_runs"] == 0
    assert t["reserved_calls"] == 2 and t["priced_calls"] == t["overrun_calls"] == 1
    assert t["peak_usd"] == "0.050344" and t["complete_peak_usd"] is None
    assert t["suggested_reserve_usd_per_call"] is None
    assert t["projected_reserve_usd_per_call"] == "0.060413"
    monkeypatch.setattr(economy, "synthetic", original)
    lab.clock.now += 3600
    lab.cli(simulate=True)
    t = lab.cli()["targets"][0]
    assert t["complete_priced_runs"] == 1 and t["runs"] == 2 and t["coverage"] == "partial"
    assert t["suggested_reserve_usd_per_call"] is None and "partial_peak" in t["alerts"]


def test_missing_usage_and_unconfirmed_reservation_are_not_zero_cost(lab, monkeypatch):
    lab.doc["targets"] = [lab.cache]
    original = economy.synthetic

    def incomplete(p, request, sample=None):
        body = json.loads(original(p, request, sample).body)
        if request.turn == 2:
            body.pop("usage")
        return core.Reply(200, "application/json", json.dumps(body))

    monkeypatch.setattr(economy, "synthetic", incomplete)
    lab.cli(simulate=True)
    lab.clock.now += 3600
    schedule = parse(lab.doc)
    with closing(connect(lab.db)) as db:
        Ledger(db).claim(schedule.probes[0], schedule, lab.clock.now, configured=True)
    t = lab.cli()["targets"][0]
    assert t["runs"] == 2 and t["complete_priced_runs"] == 0 and t["unconfirmed_runs"] == 1
    assert t["reserved_calls"] == 8 and t["priced_calls"] == 3
    assert t["suggested_reserve_usd_per_call"] is None


def test_missing_observation_does_not_hide_an_earlier_overrun(lab):
    lab.doc["targets"] = [lab.cache]
    lab.cache["reserve_usd_per_call"] = "0.009"
    lab.cli(simulate=True)
    with closing(connect(lab.db)) as db, db:
        payload = json.loads(db.execute("SELECT payload FROM economics").fetchone()[0])
        payload["rows"].pop()
        db.execute("UPDATE economics SET payload=?", (json.dumps(payload),))
    t = lab.cli()["targets"][0]
    assert t["unconfirmed_runs"] == t["overrun_runs"] == t["overrun_calls"] == 1
    assert t["suggested_reserve_usd_per_call"] is None and t["complete_priced_runs"] == 0


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(rows=[d["rows"][1]] * 4),
        lambda d: d["rows"].reverse(),
        lambda d: d["rows"][0].update(stage="private-stage"),
        lambda d: d["rows"][0].update(expected_usd="0"),
        lambda d: d["rows"][0].update(input_tokens=42),
        lambda d: d["rows"][0].update(output_tokens=9000),
        lambda d: d["rows"][0].update(cost_status="missing_rate", expected_usd=None),
        lambda d: d["rows"][0].update(http=403),
        lambda d: d["rows"][0].update(success=1),
        lambda d: d.update(attempts=3),
        lambda d: d.update(priced=0),
        lambda d: d.update(reserve_overrun_micros=0),
        lambda d: d.update(expected_usd="0"),
    ],
)
def test_inconsistent_rows_and_cached_totals_cannot_lower_reserve(lab, edit):
    lab.doc["targets"] = [lab.cache]
    lab.cache["reserve_usd_per_call"] = "0.009"
    lab.cli(simulate=True)
    with closing(connect(lab.db)) as db, db:
        payload = json.loads(db.execute("SELECT payload FROM economics").fetchone()[0])
        edit(payload)
        db.execute("UPDATE economics SET payload=?", (json.dumps(payload),))
    lab.cli(code=2)


def test_gap_in_middle_keeps_verified_prices_on_both_sides(lab):
    lab.doc["targets"] = [lab.cache]
    lab.cache["reserve_usd_per_call"] = "0.009"
    lab.cli(simulate=True)
    with closing(connect(lab.db)) as db, db:
        payload = json.loads(db.execute("SELECT payload FROM economics").fetchone()[0])
        payload["rows"].pop(1)
        db.execute("UPDATE economics SET payload=?", (json.dumps(payload),))
    t = lab.cli()["targets"][0]
    assert t["priced_calls"] == 3 and t["unconfirmed_runs"] == 1
    assert t["overrun_calls"] == 2 and t["overrun_guard_usd"] == "0.002688"
    assert t["suggested_reserve_usd_per_call"] is None


@pytest.mark.parametrize("column", ["extra", "reserve", "calls"])
def test_negative_daily_values_cannot_inflate_remaining_budget(lab, column):
    lab.cli(simulate=True)
    with closing(connect(lab.db)) as db, db:
        db.execute(f"UPDATE daily SET {column}=-1")
    lab.cli(code=2)


def test_zeroed_sample_cannot_hide_a_paid_turn(lab):
    lab.cli(simulate=True)
    with closing(connect(lab.db)) as db, db:
        db.execute("UPDATE samples SET calls=0,reserve=0 WHERE id=1")
    lab.cli(code=2)


def test_zero_is_a_known_price_and_never_reduces_the_reserve(lab):
    lab.doc["targets"] = [lab.cache]
    lab.cache["tariff"] = dict.fromkeys(lab.cache["tariff"], "0")
    lab.cli(simulate=True)
    t = lab.cli()["targets"][0]
    assert t["coverage"] == "complete" and t["peak_usd"] == "0"
    assert t["suggested_reserve_usd_per_call"] == t["reserve_usd_per_call"] == "0.020000"
    assert not t["alerts"]


def test_unpriced_targets_remain_in_shared_plan(lab):
    lab.cache.pop("tariff")
    other = json.loads((ROOT / "quality.example.json").read_text(encoding="utf-8"))["targets"][0]
    lab.doc["targets"] = [lab.cache, other]
    lab.cli(simulate=True)
    report = lab.cli()
    assert [t["coverage"] for t in report["targets"]] == ["no_tariff", "no_audit"]
    assert all(t["peak_usd"] is None for t in report["targets"])
    assert not report["projection"]["fully_priced"]
    assert report["projection"]["planned_reserve_usd"] == report["plan"]["planned_reserve_usd"]


def test_run_cost_above_daily_budget_and_budget_skip(lab):
    lab.doc["targets"] = [lab.cache]
    lab.doc["daily_budget_usd"] = "0.010"
    lab.cache["reserve_usd_per_call"] = "0.001"
    lab.cli(simulate=True)
    lab.clock.now += 3600
    lab.cli(simulate=True)
    report = lab.cli()
    t = report["targets"][0]
    assert t["runs"] == t["budget_skips"] == 1
    assert {"run_exceeds_budget", "budget_skip", "reserve_overrun"} <= set(t["alerts"])
    assert t["suggested_reserve_usd_per_call"] is None
    assert report["today"]["over_budget"] and report["today"]["remaining_usd"] == "0.000000"
    assert report["today"]["extra_guard_usd"] == "0.010001"
    assert t["overrun_guard_usd"] == "0.018688"


@pytest.mark.parametrize("change", ["target", "rate", "reserve", "daily_calls", "daily_budget_usd"])
def test_wrong_label_signature_or_fixed_daily_limits_are_rejected(lab, change):
    lab.cli(simulate=True)
    if change == "target":
        lab.cache["id"] = "other"
    elif change == "rate":
        lab.cache["tariff"]["read"] = "0.21"
    elif change == "reserve":
        lab.cache["reserve_usd_per_call"] = "0.009"
    else:
        lab.doc[change] = 230 if change == "daily_calls" else "3.01"
    lab.cli(code=2)


def test_no_implicit_creation_or_migration(lab):
    lab.cli(code=2)
    lab.doc["targets"] = json.loads((ROOT / "monitor.example.json").read_text())["targets"][:1]
    probe = parse(lab.doc).probes[0]
    with closing(connect(lab.db)) as db, db:
        for sql in monitor_store._SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO kya_monitor VALUES ('simulate',1)")
        db.execute("INSERT INTO targets(target,signature) VALUES (?,?)", (probe.name, probe.signature))
    assert lab.cli()["targets"][0]["coverage"] == "no_audit"


@pytest.mark.parametrize(
    "price,expected",
    [("0", 0), ("0.000000000000000000000001", 1), ("0.000005", 6), ("0.000005000000000000000001", 7)],
)
def test_margin_rounded_up_exactly_once(price, expected):
    assert reserve._padded(billing._units(price)) == expected
