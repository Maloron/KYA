"""Reconcile the calendar with the monthly forecast, without a network or a key."""

import calendar
from copy import deepcopy
from decimal import Decimal

import pytest

from kya import cadence


def target(name, **options):
    row = {
        "id": name,
        "provider": "vendor-a",
        "model": "sample/model-1",
        "api": "chat",
        "cases": ["text.json", "tool.sse"],
        "daily_usd": "0.000123",
        "api_usd": "0.01",
        "quality_usd": "0.004",
        "dubias_usd": "0.03",
    }
    return {**row, **options}


def config(*targets):
    return {"format": "kya.cadence/1", "targets": list(targets)}


def test_defaults_and_reusable_normalized_rows():
    doc = config(target("a" * 32))
    initial = deepcopy(doc)
    parsed = cadence.parse(doc)
    assert parsed == [dict(initial["targets"][0], weekday=0, daily_case="text.sse")]
    assert cadence.parse(config(*parsed)) == parsed
    parsed[0]["cases"].append("tool.json")
    assert doc == initial


def test_one_complete_enrollment_and_five_full_mondays():
    doc = config(target("alpha"))
    plan = cadence.plan(doc, "2024-01", include_onboarding=True)
    row = plan["summary"]
    assert row["weekly_runs"] == 5
    assert row["daily_runs"] == 93
    assert row["onboarding_runs"] == 1
    assert row["daily"] == {"calls": 93, "usd": "0.011439"}
    assert row["weekly"] == {"calls": 100, "usd": "0.52"}
    assert row["onboarding"] == {"calls": 20, "usd": "0.104"}
    assert row["recurring"] == {"calls": 193, "usd": "0.531439"}
    assert row["total"] == {"calls": 213, "usd": "0.635439"}
    assert row["reserve_usd"] == "0.7625268"
    assert row["blocks"] == {
        "daily": row["daily"],
        "api": {"calls": 18, "usd": "0.06"},
        "quality": {"calls": 48, "usd": "0.024"},
        "dubias": {"calls": 54, "usd": "0.54"},
    }
    normal = cadence.plan(doc, "2024-01")
    assert normal["summary"]["total"] == row["recurring"]
    assert normal["summary"]["onboarding"] == {"calls": 0, "usd": "0"}
    assert "vendor-a" in cadence.describe(plan)
    assert "0.7625268" in cadence.describe(plan)
    assert "не входит" in cadence.describe(normal)


def test_weekly_cost_equals_onboarding_and_never_displaces_short_probes():
    doc = config(target("a"), target("b", daily_case="text.json", weekday=3, dubias_usd=None))
    events = cadence.events(doc, "2024-02-29")
    signup = cadence.events(doc, "2024-02-29", onboarding=True)
    assert len({e["id"] for e in events + signup}) == 9
    assert events == cadence.events(config(*reversed(doc["targets"])), "2024-02-29")
    assert [e["at"][11:13] for e in events] == ["00", "00", "04", "08", "08", "16", "16"]
    assert all(e["at"].endswith("Z") for e in events + signup)
    assert [e["kind"] for e in signup] == ["onboarding", "onboarding"]
    weekly = events[2]
    assert weekly["kind"] == "weekly" and weekly["target"] == "b"
    assert weekly["blocks"] == signup[1]["blocks"]
    assert weekly["blocks"]["dubias"] == {"calls": 0, "usd": "0"}
    assert weekly["calls"] == 11 and weekly["usd"] == "0.014"
    assert all(e["calls"] == 1 for e in events if e["kind"] == "daily")


@pytest.mark.parametrize("year,month", [(2023, 2), (2024, 2), (2026, 12), (2027, 1), (2027, 4)])
def test_month_equals_explicit_slots_and_provider_totals(year, month):
    doc = config(
        target("b", provider="vendor-b", api="gemini", model="google/gemini-3-pro"),
        target("a", api="responses", weekday=6, dubias_usd=None),
        target("c", api="messages", weekday=3, cases=["dialogue.sse", "refs.json"]),
    )
    period = f"{year:04d}-{month:02d}"
    plan = cadence.plan(doc, period, include_onboarding=True)
    assert [r["provider"] for r in plan["providers"]] == ["vendor-a", "vendor-b"]
    assert plan["providers"][0]["target_count"] == 2
    assert plan["summary"]["dubias_targets"] == 2
    slots = cadence.events(doc, f"{period}-01", onboarding=True)
    for day in range(1, calendar.monthrange(year, month)[1] + 1):
        slots.extend(cadence.events(doc, f"{period}-{day:02d}"))
    assert len({e["id"] for e in slots}) == len(slots)
    for row in [*plan["targets"], *plan["providers"], plan["summary"]]:
        group = [
            e
            for e in slots
            if row.get("provider", e["provider"]) == e["provider"]
            and row.get("id", e["target"]) == e["target"]
        ]
        assert row["total"]["calls"] == sum(e["calls"] for e in group)
        assert Decimal(row["total"]["usd"]) == sum(Decimal(e["usd"]) for e in group)
        assert row["total"]["calls"] == sum(b["calls"] for b in row["blocks"].values())
        assert Decimal(row["total"]["usd"]) == sum(Decimal(b["usd"]) for b in row["blocks"].values())


def test_fractional_reserve_rounded_up_only_after_aggregation():
    rate = "0.000000000001"
    doc = config(
        *(target(name, api_usd=rate, quality_usd=rate, daily_usd=rate, dubias_usd=None) for name in "ab")
    )
    plan = cadence.plan(doc, "2023-02", margin_pct=20)
    assert plan["summary"]["total"]["usd"] == "0.000000000184"
    assert plan["summary"]["reserve_usd"] == "0.000000000221"
    assert plan["targets"][0]["reserve_usd"] == "0.000000000111"
    assert cadence.plan(doc, "2023-02", margin_pct=0)["summary"]["reserve_usd"] == "0.000000000184"


@pytest.mark.parametrize(
    "patch",
    [
        {"api": "other"},
        {"id": "reference"},
        {"id": "a" * 33},
        {"id": "sk-test"},
        {"provider": "https://invalid.example"},
        {"provider": "sk-test"},
        {"provider": "a|b"},
        {"model": "https://invalid.example"},
        {"model": "one/two/three"},
        {"api": "gemini", "model": "unknown/gemini-3-pro"},
        {"api": "gemini", "model": "google/gemini-3-pro:latest"},
        {"cases": ["text.sse"] * 2},
        {"cases": []},
        {"cases": ["quality.json"]},
        {"cases": [{}]},
        {"weekday": True},
        {"weekday": -1},
        {"weekday": 7},
        {"daily_case": "tool.json"},
        {"daily_usd": 1.0},
        {"api_usd": "1e-3"},
        {"dubias_usd": "0"},
        {"quality_usd": "-1"},
        {"daily_usd": "0.0000000000001"},
        {"daily_usd": None},
        {"base_url": "private-value"},
    ],
)
def test_strict_settings_and_no_input_echo(patch):
    with pytest.raises(ValueError) as err:
        cadence.plan(config({**target("a"), **patch}), "2024-01")
    assert "private-value" not in str(err.value)


def test_required_fields_unique_target_ids_and_calendar_validation():
    row = target("a")
    incomplete = {key: value for key, value in row.items() if key != "dubias_usd"}
    for invalid in [
        config(),
        config(row, row),
        config(incomplete),
        dict(config(row), extra=True),
        dict(config(row), format="v2"),
    ]:
        with pytest.raises(ValueError):
            cadence.parse(invalid)
    doc = config(row)
    for month in ["2024-00", "2024-13", "2024-1", "2024-W01", "0000-02", True]:
        with pytest.raises(ValueError):
            cadence.plan(doc, month)
    for date in ["2024-1-01", "20240101", "2023-02-29", False]:
        with pytest.raises(ValueError):
            cadence.events(doc, date)
    for val in [-1, 1.3, True, 1001]:
        with pytest.raises(ValueError):
            cadence.plan(doc, "2024-01", margin_pct=val)
    with pytest.raises(ValueError):
        cadence.plan(doc, "2024-01", include_onboarding=1)
    with pytest.raises(ValueError):
        cadence.events(doc, "2024-01-01", onboarding=1)
