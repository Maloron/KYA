"""Reconcile service settings, UTC slots and budgets with the existing offline cadence."""

import json
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from kya import cadence, cadence_run, service_plan


def target(name, **options):
    return {
        "id": name,
        "provider": "vendor",
        "model": "sample/model",
        "api": "responses",
        "cases": ["tool.json", "dialogue.sse"],
        "daily_usd": "0.000001",
        "api_usd": "0.002",
        "quality_usd": "0.003",
        "dubias_usd": "0.04",
        **options,
    }


def config(*rows, **options):
    return {"format": service_plan.FORMAT, "targets": list(rows), **options}


def test_upgrade_example_and_match_default_workload():
    original = json.loads((Path(__file__).parents[1] / "cadence.example.json").read_text(encoding="utf-8"))
    before = deepcopy(original)
    parsed = service_plan.parse(original)
    assert parsed == {
        "format": "kya.service/1",
        "targets": [
            dict(row, enabled=True, daily_hours=[0, 8, 16], weekly_hour=4)
            for row in cadence.parse(original)
        ],
        "grace_sec": 900,
        "monthly_calls": None,
        "monthly_budget_usd": None,
    }
    assert service_plan.parse(parsed) == parsed
    expected = cadence.plan(original, "2024-01", include_onboarding=True)
    actual = service_plan.plan(parsed, "2024-01", include_onboarding=True)
    assert {key: actual[key] for key in expected} == expected
    assert not actual["would_exceed_budget"] and not actual["reserve_exceeds_budget"]
    for onboarding in (False, True):
        events = service_plan.events(original, "2024-01-01", onboarding=onboarding)
        assert events == cadence_run.tasks(original, "2024-01-01", onboarding=onboarding)
    parsed["targets"][0]["cases"].clear()
    parsed["targets"][0]["daily_hours"].clear()
    assert parsed["targets"][1]["daily_hours"] == [0, 8, 16] and original == before


def test_custom_time_collision_keeps_both_checks_and_limit_overrides():
    doc = config(
        target(
            "b", daily_hours=[23, 3, 5], weekday=3, weekly_hour=3, api_max_tokens=120, dubias_max_tokens=63
        ),
        target("a", daily_hours=[3, 12, 21], dubias_usd=None),
        target("c", enabled=False),
    )
    before = deepcopy(doc)
    events = service_plan.events(doc, "2024-02-29")
    assert [event["id"] for event in events] == [
        "a:daily:2024-02-29T03:00:00Z",
        "b:daily:2024-02-29T03:00:00Z",
        "b:weekly:2024-02-29T03:00:00Z",
        "b:daily:2024-02-29T05:00:00Z",
        "a:daily:2024-02-29T12:00:00Z",
        "a:daily:2024-02-29T21:00:00Z",
        "b:daily:2024-02-29T23:00:00Z",
    ]
    weekly = events[2]
    first, second = service_plan.events(doc, "2024-02-29", onboarding=True)
    assert first["steps"][2]["runs"] == 0
    assert second["id"] == "b:onboarding:2024-02-29T00:00:00Z"
    assert second["steps"] == weekly["steps"] and second["blocks"] == weekly["blocks"]
    api, quality, dubias = weekly["steps"]
    assert api["max_tokens"] == 120 and dubias["max_tokens"] == 63
    assert quality["cases"] == ["quality.json"] and dubias["calls"] == 9
    assert doc == before
    normalized = service_plan.parse(doc)
    assert normalized["targets"][0]["daily_hours"] == [3, 5, 23]
    normalized["targets"][0]["daily_hours"].clear()
    assert doc == before

    month = service_plan.plan(doc, "2024-02", include_onboarding=True)
    assert [row["id"] for row in month["targets"]] == ["b", "a"]
    assert month["summary"]["target_count"] == 2 and month["summary"]["dubias_targets"] == 1
    slots = [first, second]
    for day in range(1, 30):
        slots.extend(service_plan.events(doc, f"2024-02-{day:02d}"))
    total = month["summary"]["total"]
    assert total["calls"] == sum(event["calls"] for event in slots)
    assert Decimal(total["usd"]) == sum(Decimal(event["usd"]) for event in slots)


def test_precise_budget_boundaries_with_margin_and_onboarding():
    rate = "0.000000000001"
    row = target("a", cases=["text.json"], api_usd=rate, quality_usd=rate, daily_usd=rate, dubias_usd=None)
    doc = config(row, monthly_budget_usd="0.000000000092", monthly_calls=120)
    exact = service_plan.plan(doc, "2023-02")
    assert exact["summary"]["total"] == {"usd": doc["monthly_budget_usd"], "calls": 120}
    assert exact["reserve_exceeds_budget"] and not exact["would_exceed_budget"]
    assert not service_plan.plan(doc, "2023-02", margin_pct=0)["reserve_exceeds_budget"]
    extra = service_plan.plan(doc, "2023-02", include_onboarding=True)
    assert extra["would_exceed_budget"] and extra["usd_exceeds_budget"] and extra["calls_exceed_budget"]
    calls = service_plan.plan(dict(doc, monthly_calls=119), "2023-02")
    assert calls["would_exceed_budget"] and calls["calls_exceed_budget"] and not calls["usd_exceeds_budget"]
    price = service_plan.plan(dict(doc, monthly_budget_usd="0.000000000091"), "2023-02")
    assert price["would_exceed_budget"] and price["usd_exceeds_budget"] and not price["calls_exceed_budget"]
    huge = config(target("b", daily_usd="999999999999"), monthly_budget_usd="1000000000000")
    assert service_plan.plan(huge, "2023-02")["usd_exceeds_budget"]


def test_disabled_rows_have_no_projections_and_do_not_bypass_calendar_validation():
    doc = config(target("a", enabled=False), monthly_calls=1, monthly_budget_usd="0.000000000001")
    plan = service_plan.plan(doc, "2024-02", include_onboarding=True)
    assert plan["targets"] == plan["providers"] == [] and plan["days"] == 29
    assert not plan["would_exceed_budget"] and not plan["reserve_exceeds_budget"]
    counts = plan["summary"]
    assert (
        counts["target_count"]
        == counts["daily_runs"]
        == counts["weekly_runs"]
        == counts["onboarding_runs"]
        == 0
    )
    zero = {"calls": 0, "usd": "0"}
    assert counts["blocks"] == dict.fromkeys(["api", "daily", "quality", "dubias"], zero)
    assert counts["total"] == zero and counts["reserve_usd"] == "0"
    assert service_plan.events(doc, "2024-02-29") == service_plan.next_slots(doc, 0) == []
    assert service_plan.events(doc, "2024-02-29", onboarding=True) == []
    with pytest.raises(ValueError):
        service_plan.events(doc, "2023-02-29")
    with pytest.raises(ValueError):
        service_plan.plan(doc, "2024-00")
    with pytest.raises(ValueError):
        service_plan.plan(doc, "2024-01", margin_pct=True)


def test_exact_slot_and_next_interval_across_utc_year_boundary():
    doc = config(
        target("a", daily_hours=[23, 4, 17], weekday=6, weekly_hour=23), target("b", enabled=False)
    )
    sunday = int(datetime(2023, 12, 31, 23, tzinfo=timezone.utc).timestamp())
    for now in (sunday - 1, sunday):
        assert service_plan.next_slots(doc, now) == [{"target": "a", "daily": sunday, "weekly": sunday}]
    assert service_plan.next_slots(doc, sunday + 1) == [
        {"target": "a", "daily": sunday + 5 * 3600, "weekly": sunday + 7 * 86400}
    ]
    assert service_plan.next_slots(config(target("a", weekday=3, weekly_hour=0)), 0) == [
        {"target": "a", "daily": 0, "weekly": 0}
    ]
    for invalid in [True, 1.0, None]:
        with pytest.raises(ValueError):
            service_plan.next_slots(doc, invalid)


def test_next_slots_match_expanded_events_for_every_weekday_across_leap_day():
    doc = config(
        *(target(f"day-{n}", weekday=n, weekly_hour=n, daily_hours=[n, n + 4, n + 16]) for n in range(7))
    )
    now = int(datetime(2024, 2, 28, 12, 0, 1, tzinfo=timezone.utc).timestamp())
    first = {}
    for day in range(8):
        date = datetime.fromtimestamp(now + 86400 * day, timezone.utc).date().isoformat()
        for event in service_plan.events(doc, date):
            at = int(datetime.fromisoformat(event["at"].replace("Z", "+00:00")).timestamp())
            if at >= now:
                first.setdefault((event["target"], event["kind"]), at)
    assert service_plan.next_slots(doc, now) == [
        {"target": row["id"], **{kind: first[row["id"], kind] for kind in ("daily", "weekly")}}
        for row in doc["targets"]
    ]


@pytest.mark.parametrize(
    "patch",
    [
        {"monthly_budget_usd": value}
        for value in [False, 1, 0.1, "0", "00.1", "1e2", "-1", "0.0000000000001", "1.", " 1"]
    ]
    + [{"monthly_calls": value} for value in [False, 0, -1, 1.5, "1"]]
    + [{"grace_sec": value} for value in [True, 0, 3601, 1.0, None]]
    + [{"format": "kya.service/2"}, {"key": "private-value"}, {"enabled": True}],
)
def test_invalid_global_settings(patch):
    with pytest.raises(ValueError) as err:
        service_plan.parse(config(target("a"), **patch))
    assert "private-value" not in str(err.value)


@pytest.mark.parametrize(
    "patch",
    [
        {"daily_hours": value}
        for value in [[], [1, 2], [1, 2, 3, 4], [1, 1, 2], [True, 2, 3], [0, 1, 24], [-1, 1, 2], "012"]
    ]
    + [
        {"weekly_hour": 24},
        {"weekly_hour": False},
        {"weekday": 7},
        {"enabled": 1},
        {"base_url": "https://private-value.example"},
        {"api_key": "private-value"},
        {"key_env": "private-value"},
        {"token": "private-value"},
        {"headers": {"Authorization": "private-value"}},
        {"provider": "Bearer-private-value"},
        {"provider": "sk-private-value"},
        {"id": "sk-private-value"},
        {"model": "provider/sk-private-value"},
        {"model": "https://private-value.example"},
        {"cases": ["private-value"]},
    ],
)
def test_reject_unsafe_or_invalid_rows_even_when_disabled(patch):
    doc = config(dict(target("a", enabled=False), **patch))
    with pytest.raises(ValueError) as err:
        service_plan.parse(doc)
    assert "private-value" not in str(err.value)


def test_grace_bounds_and_strict_cadence_import():
    for seconds in (1, 3600):
        assert service_plan.parse(config(target("a"), grace_sec=seconds))["grace_sec"] == seconds
    for invalid in [
        None,
        config(),
        config(target("a"), target("a", enabled=False)),
        config(target("a", enabled=True), format=cadence.FORMAT),
        config(target("a"), format=cadence.FORMAT, grace_sec=3),
    ]:
        with pytest.raises(ValueError):
            service_plan.parse(invalid)
