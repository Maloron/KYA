"""Expand a UTC day into bounded local checks. Never resolve a key or run Dubias."""

from . import billing, cadence, core, demo, extended, identity, quality
from . import monitor_config as monitor
from .fingerprint_flow import SAMPLES

MAX_CALLS = 10_000
_CASES = {case.name: case for case in extended.profile("extended")}


def _step(kind, row, budget):
    runs = 1
    settings = {}
    if kind + "_max_tokens" in row:
        settings["max_tokens"] = row[kind + "_max_tokens"]
    if kind == "dubias":
        names = []
        runs = identity.MIN_RUNS if row["dubias_usd"] is not None else 0
        settings["samples_per_run"] = SAMPLES
        calls = runs * SAMPLES
    elif kind == "quality":
        names = ["quality.json"]
        calls = len(quality.TASKS)
    else:
        names = [row["daily_case"]] if kind == "daily" else list(row["cases"])
        calls = sum(_CASES[name].calls for name in names)
    if calls != budget["calls"]:
        raise ValueError("cadence step exceeds or differs from plan")
    return {"kind": kind, "cases": names, "runs": runs, **settings, **budget}


def tasks(config, date, *, onboarding=False):
    """Keep the original slot ID and estimates when expanding each calendar event."""
    rows = {row["id"]: row for row in cadence.parse(config)}
    events = cadence.events(config, date, onboarding=onboarding)
    for event in events:
        row = rows[event["target"]]
        steps = [_step(kind, row, budget) for kind, budget in event["blocks"].items()]
        if (
            sum(s["calls"] for s in steps) != event["calls"]
            or billing.sum_usd(s["usd"] for s in steps) != event["usd"]
        ):
            raise ValueError("cadence event differs from plan")
        event["steps"] = steps
    return events


def _simulate_step(target, step):
    if step["kind"] == "dubias":
        status = "RESERVED_ONLY" if step["runs"] else "NO_COVERAGE"
        return {"status": status, "simulated_calls": 0}
    marks = {}
    if step["kind"] == "quality":
        scenarios = [quality.scenario("quality.json", marks)]
        transport = quality.simulated
    else:
        scenarios = [_CASES[name] for name in step["cases"]]
        transport = demo.transport
    result = core.run_suite(
        [target], {target.name: transport}, scenarios=scenarios, max_calls=step["calls"]
    )
    if result["calls"] != step["calls"] or any(row["status"] != "PASS" for row in result["rows"]):
        raise ValueError("local cadence simulation did not match plan")
    summary = {"status": "SIMULATED", "simulated_calls": result["calls"]}
    if step["kind"] == "quality":
        summary["score"] = quality.score(marks)
    return summary


def simulate(config, date, *, onboarding=False):
    """Exercise local protocol fixtures. Reserved samples are never identity evidence."""
    events = tasks(config, date, onboarding=onboarding)
    planned = sum(event["calls"] for event in events)
    if planned > MAX_CALLS:
        raise ValueError("too many calls for one local simulation")
    simulated = reserved = 0
    for event in events:
        target = core.Target(event["target"], event["api"], event["model"])
        for step in event["steps"]:
            step.update(_simulate_step(target, step))
            simulated += step["simulated_calls"]
            if step["kind"] == "dubias":
                reserved += step["calls"]
    if simulated + reserved != planned:
        raise ValueError("local cadence call count differs from plan")
    return {
        "format": "kya.cadence.simulation/1",
        "mode": "simulate",
        "date": date,
        "onboarding": onboarding,
        "planned_calls": planned,
        "simulated_calls": simulated,
        "dubias_reserved_calls": reserved,
        "estimated_usd": billing.sum_usd(event["usd"] for event in events),
        "spent_usd": "0",
        "live_calls": 0,
        "identity": "NOT_EVALUATED",
        "events": events,
    }


def _daily_ids(rows):
    # Quality uses the original target ID to join the trust report.
    used = {row["id"] for row in rows}
    ids = {}
    for name in sorted(used):
        candidate = "d-" + name[:30]
        suffix = 0
        while candidate in used:
            suffix += 1
            candidate = f"d{suffix}-{name[:26]}"
        ids[name] = candidate
        used.add(candidate)
    return ids


def monitor_config(config):
    """Only UTC-aligned text and quality probes, with placeholder origins."""
    targets = []
    calls = budget = 0
    rows = cadence.parse(config)
    if len(rows) > 500:
        raise ValueError("monitor supports at most 500 pairs of probes")
    daily = _daily_ids(rows)
    for row in rows:
        name = row["id"]
        version = "v1beta" if row["api"] == "gemini" else "v1"
        overrides = {}
        if row["api"] == "gemini" and row["model"].startswith("google/"):
            overrides["provider_model"] = row["model"].removeprefix("google/")
        # The Unix epoch started on Thursday (weekday 3).
        weekly = (row["weekday"] - 3) % 7 * 86_400 + cadence._WEEKLY_HOUR * 3600
        for tag, case, interval, offset, rate, count in (
            (daily[name], row["daily_case"], 28_800, 0, row["daily_usd"], 1),
            (name, "quality.json", 604_800, weekly, row["quality_usd"], len(quality.TASKS)),
        ):
            # Round the batch price up to whole microdollars per call.
            reserve = (billing.extra_micros(rate, 0) + count - 1) // count
            calls += count
            budget += reserve * count
            targets.append(
                {
                    "id": tag,
                    "api": row["api"],
                    "model": row["model"],
                    "case": case,
                    "interval_sec": interval,
                    "utc_offset_sec": offset,
                    "base_url": f"https://{name}-api.example/{version}",
                    "key_env": "KYA_MONITOR_KEY_" + name.upper().replace("-", "_"),
                    "reserve_usd_per_call": monitor.usd(reserve),
                    **overrides,
                    **({"include_usage": True} if row["api"] == "chat" and case == "text.sse" else {}),
                }
            )
    # The monitor accounts for a possible delayed slot across midnight.
    plan = monitor.parse(
        {"targets": targets, "daily_calls": calls, "daily_budget_usd": monitor.usd(budget)}
    ).plan()
    monitor.micros(plan["max_reserve_usd"])
    return {
        "targets": targets,
        "daily_calls": plan["max_calls_per_day"],
        "daily_budget_usd": plan["max_reserve_usd"],
    }
