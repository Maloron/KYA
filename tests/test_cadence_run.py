"""Dry runs must never fetch keys, issue requests or produce model identity evidence."""

import json
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from kya import cadence, cadence_run, contract, demo, extended, monitor_config, quality
from kya.monitor_store import Ledger, connect

MONDAY = "2024-01-01"


def target(name, **changes):
    return {
        "id": name,
        "provider": "example",
        "api": "chat",
        "model": "sample-1",
        "cases": ["tool.json", "dialogue.sse"],
        "daily_usd": "0.000123",
        "api_usd": "0.01",
        "quality_usd": "0.004",
        "dubias_usd": "0.03",
        **changes,
    }


def config(*targets):
    return {"format": cadence.FORMAT, "targets": list(targets)}


def test_steps_preserve_slots_and_use_identical_expanded_workloads():
    doc = config(target("a", daily_case="text.json"))
    original = deepcopy(doc)
    tasks = cadence_run.tasks(doc, MONDAY)
    first, weekly, _, last = tasks
    (enrollment,) = cadence_run.tasks(doc, MONDAY, onboarding=True)
    assert enrollment["kind"] == "onboarding" and weekly["kind"] == "weekly"
    assert enrollment["steps"] == weekly["steps"]
    assert [s["kind"] for s in weekly["steps"]] == ["api", "quality", "dubias"]
    assert [s["runs"] for s in weekly["steps"]] == [1, 1, 3]
    assert [s["calls"] for s in weekly["steps"]] == [5, len(quality.TASKS), 9]
    assert weekly["steps"][2]["samples_per_run"] == 3
    assert (
        last["steps"]
        == first["steps"]
        == [{"kind": "daily", "cases": ["text.json"], "runs": 1, "calls": 1, "usd": "0.000123"}]
    )
    assert [{k: v for k, v in e.items() if k != "steps"} for e in tasks] == cadence.events(doc, MONDAY)
    assert doc == original


@pytest.mark.parametrize("api", contract.APIS)
def test_all_builtin_cases_run_without_calling_dubias(api):
    cases = extended.profile("extended")
    doc = config(target("a", api=api, cases=[case.name for case in cases]))
    result = cadence_run.simulate(doc, MONDAY, onboarding=True)
    api_step, batch, fingerprint = result["events"][0]["steps"]
    assert api_step["simulated_calls"] == sum(c.calls for c in cases)
    assert batch["score"]["correct"] == batch["score"]["graded"] == len(quality.TASKS)
    assert fingerprint["status"] == "RESERVED_ONLY" and fingerprint["simulated_calls"] == 0
    assert result["dubias_reserved_calls"] == 9
    assert result["simulated_calls"] + result["dubias_reserved_calls"] == result["planned_calls"]
    assert result["estimated_usd"] == "0.104"
    assert result["identity"] == "NOT_EVALUATED" and result["live_calls"] == 0
    assert result["spent_usd"] == "0"
    assert quality.TASKS[0].prompt not in json.dumps(result, ensure_ascii=False)
    assert result == cadence_run.simulate(doc, MONDAY, onboarding=True)


def test_no_coverage_and_no_weekly_reserve_for_other_weekdays():
    doc = config(target("a", dubias_usd=None), target("b", weekday=3))
    result = cadence_run.simulate(doc, MONDAY)
    assert len(result["events"]) == 7
    (weekly,) = [e for e in result["events"] if e["kind"] == "weekly"]
    fp = weekly["steps"][-1]
    assert fp["kind"] == "dubias" and fp["runs"] == 0 and fp["status"] == "NO_COVERAGE"
    assert result["dubias_reserved_calls"] == 0
    assert result["simulated_calls"] == result["planned_calls"] == 6 + 5 + len(quality.TASKS)
    assert result["estimated_usd"] == "0.014738"


@pytest.mark.parametrize("fault", ["step", "total", "cost", "oversize"])
def test_invalid_or_oversized_plan_rejected_before_first_simulated_call(monkeypatch, fault):
    doc = config(target("a"))
    events = cadence.events(doc, MONDAY)
    if fault == "step":
        events[1]["blocks"]["api"]["calls"] += 1
        events[1]["calls"] += 1
    elif fault == "total":
        events[1]["calls"] -= 1
    elif fault == "cost":
        events[1]["usd"] = "0"
    else:
        monkeypatch.setattr(cadence_run, "MAX_CALLS", sum(e["calls"] for e in events) - 1)
    monkeypatch.setattr(cadence, "events", lambda *args, **kwargs: events)
    monkeypatch.setattr(demo, "transport", lambda request: pytest.fail("unexpected simulation"))
    with pytest.raises(ValueError):
        cadence_run.simulate(doc, MONDAY)


def test_a_broken_local_fixture_cannot_be_counted_as_a_success(monkeypatch):
    monkeypatch.setattr(quality, "simulated", lambda request: None)
    with pytest.raises(ValueError, match="simulation"):
        cadence_run.simulate(config(target("a")), MONDAY, onboarding=True)


def test_monitor_template_has_no_real_origins_and_reserves_late_slots(monkeypatch):
    monkeypatch.setenv("KYA_MONITOR_KEY_A", "do-not-read")
    doc = config(
        target("a", daily_usd="0.000000000001", quality_usd="0.000008000001"),
        target("a" * 32, api="gemini", daily_case="text.json"),
    )
    template = cadence_run.monitor_config(doc)
    assert "do-not-read" not in json.dumps(template)
    assert all("-api.example/" in t["base_url"] for t in template["targets"])
    daily, batch, other, _ = template["targets"]
    assert daily["key_env"] == batch["key_env"] == "KYA_MONITOR_KEY_A"
    assert daily["key_env"] != other["key_env"]
    assert daily["case"] == "text.sse" and daily["interval_sec"] == 28_800
    assert daily["include_usage"] is True
    assert "include_usage" not in batch and "include_usage" not in other
    assert batch["case"] == "quality.json" and batch["interval_sec"] == 604_800
    assert daily["reserve_usd_per_call"] == "0.000001"
    assert batch["reserve_usd_per_call"] == "0.000002"
    assert other["case"] == "text.json" and other["base_url"].endswith("/v1beta")
    plan = monitor_config.parse(template).plan()
    assert template["daily_calls"] == plan["max_calls_per_day"] == 2 * (3 + 2 * len(quality.TASKS))
    assert not plan["could_exceed_budget"]
    assert template["daily_budget_usd"] == plan["max_reserve_usd"]


def test_template_budgets_group_weekly_runs_by_utc_day():
    doc = config(
        target("a", daily_usd="0.00015", quality_usd="0.004", weekday=0),
        target("b", daily_usd="0.00030", quality_usd="0.010", weekday=1),
    )
    template = cadence_run.monitor_config(doc)
    plan = monitor_config.parse(template).plan()
    assert plan["planned_calls"] == 14 and plan["planned_reserve_usd"] == "0.011350"
    assert plan["max_calls_per_day"] == template["daily_calls"] == 30
    assert plan["max_reserve_usd"] == template["daily_budget_usd"] == "0.025350"
    assert not plan["could_exceed_budget"]
    # A lower budget covers the normal schedule but cannot cover two delayed batches.
    template.update(daily_calls=14, daily_budget_usd="0.011350")
    plan = monitor_config.parse(template).plan()
    assert not plan["would_exceed_budget"] and plan["could_exceed_budget"]


def test_budget_uses_separate_peaks_for_calls_and_cost():
    doc = config(
        target("a", daily_usd="0.0001", quality_usd="0.004", weekday=0),
        target("b", daily_usd="0.0001", quality_usd="0.004", weekday=0),
        target("c", daily_usd="0.0001", quality_usd="0.012", weekday=1),
    )
    plan = monitor_config.parse(cadence_run.monitor_config(doc)).plan()
    assert plan["planned_calls"] == 25 and plan["planned_reserve_usd"] == "0.012900"
    assert plan["max_calls_per_day"] == 49 and plan["max_reserve_usd"] == "0.032900"


def test_daily_ids_do_not_shadow_quality_ids_even_with_a_shared_prefix():
    rows = [
        target("a"),
        target("d-a", daily_case="text.json"),
        target("d1-a", api="messages"),
        target("z" * 31 + "a"),
        target("z" * 31 + "b"),
    ]
    probes = cadence_run.monitor_config(config(*rows))["targets"]
    assert [t["id"] for t in probes[1::2]] == [r["id"] for r in rows]
    assert len({t["id"] for t in probes}) == 2 * len(rows)
    assert "include_usage" not in probes[2] and "include_usage" not in probes[4]
    reverse = cadence_run.monitor_config(config(*reversed(rows)))["targets"]
    assert reverse[::2] == probes[::2][::-1]


def test_monitor_matches_utc_calendar_across_all_weekdays(tmp_path):
    monday = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
    rows = [target(f"route-{n}", weekday=n) for n in range(7)]
    template = cadence_run.monitor_config(config(*rows))
    schedule = monitor_config.parse(template)
    with closing(connect(tmp_path / "slots.sqlite")) as db:
        ledger = Ledger(db)
        ledger.initialize(schedule, "simulate", now=monday + 1)
        due = ledger.slots()
        for n in range(7):
            daily, batch = schedule.probes[2 * n : 2 * n + 2]
            assert daily.utc_offset_sec == 0 and daily.interval == 8 * 3600
            assert due[daily.name] == monday + 8 * 3600
            assert due[batch.name] == monday + n * 86400 + 4 * 3600
            assert batch.interval == 7 * 86400


def test_gemini_uses_short_wire_name_and_keeps_canonical_model_for_evidence():
    doc = config(
        target("gemini", api="gemini", model="google/gemini-3-pro"),
        target("other", api="chat", model="google/gemini-3-pro"),
    )
    template = cadence_run.monitor_config(doc)
    schedule = monitor_config.parse(template)
    for probe in schedule.probes[:2]:
        assert probe.endpoint.model == "gemini-3-pro"
        assert probe.target.model == "google/gemini-3-pro"
    assert schedule.probes[2].endpoint.model == "google/gemini-3-pro"


def test_template_refuses_more_than_1000_probes_or_unrepresentable_amounts():
    with pytest.raises(ValueError):
        cadence_run.monitor_config(config(*(target(f"a{i}") for i in range(501))))
    with pytest.raises(ValueError):
        cadence_run.monitor_config(config(target("a", daily_usd="4000000")))
