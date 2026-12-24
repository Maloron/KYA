"""Read-only reserve review. Never use a cheap call to offset a more expensive one."""

from dataclasses import replace

from . import billing, economy
from .common import parse_json
from .monitor_config import check, usd

MARGIN_PCT = 20
_MICRO = 10 ** (billing._USD_DIGITS - 6)


def _padded(units):
    # Apply the margin before rounding a single time, up to a whole microdollar.
    return (units * (100 + MARGIN_PCT) + 100 * _MICRO - 1) // (100 * _MICRO)


def checked_observations(p, data, count):
    """Reprice each recorded turn. A gap may lower coverage, never duplicate a cheap turn."""
    check(p.audit is not None and data["tariff"] == p.audit.tariff)
    rows = data["rows"]
    check(isinstance(rows, list) and len(rows) <= count <= p.case.calls)
    name = p.case.name
    stages = (
        economy.CACHE
        if name in economy.CACHE_CASES
        else economy.TOKENS
        if name in economy.TOKEN_CASES
        else ("single",)
    )
    available = iter(stages[:count])
    priced = []
    checked = []
    for r in rows:
        check(r["stage"] in available)
        code = r["http"]
        check(code is None or (type(code) is int and 100 <= code <= 599))
        check(type(r["success"]) is bool and (not r["success"] or code == 200))
        check(r["usage_status"] in ("ok", "missing", "invalid"))
        if r["usage_status"] == "ok":
            check(code == 200 and type(r["output_tokens"]) is int and 1 <= r["output_tokens"] <= p.tokens)
            check(r["reasoning_tokens"] is None or r["reasoning_tokens"] < r["output_tokens"])
            check(p.target.api != "gemini" or not r["write_tokens"])
            check(p.target.api == "messages" or not r.get("write_1h_tokens"))
            check(p.target.api == "gemini" or not r["tool_tokens"])
        price = billing.price(p.audit.tariff, dict(r, api=p.target.api))
        checked.append(dict(r, **price))
        # Older ledgers assumed no writes for OpenAI APIs. Validate the historical
        # amount but exclude it from reserve recommendations if the split matters.
        if (
            p.target.api in ("chat", "responses")
            and "cache_write_accounting" not in data
            and price["cost_status"] == "unknown_split"
            and r["write_tokens"] is None
            and r["cost_status"] in ("ok", "missing_rate")
        ):
            price = billing.price(p.audit.tariff, dict(r, api=p.target.api, write_tokens=0))
        check(price["cost_status"] == r["cost_status"] and price["expected_usd"] == r["expected_usd"])
        check(r["usage_status"] != "ok" or price["cost_status"] != "invalid_usage")
        if price["cost_status"] == "ok":
            priced.append(price["expected_usd"])
    if len(rows) == count:
        # A partial ledger can still reveal an overrun. Reconcile totals only for intact rows.
        check(type(data["attempts"]) is int and data["attempts"] == count)
        check(type(data["priced"]) is int and data["priced"] == len(priced))
        check(data["expected_usd"] == billing.sum_usd(priced))
        guard = sum(billing.extra_micros(price, p.reserve) for price in priced)
        check(type(data["reserve_overrun_micros"]) is int and data["reserve_overrun_micros"] == guard)
    return checked


def _history(db, p, since, now, version):
    if version == 2:
        rows = db.execute(
            """SELECT s.id,s.at,s.outcome,s.calls,s.reserve,e.payload FROM samples s
               LEFT JOIN economics e ON s.id=e.sample
               WHERE s.target=? AND s.at BETWEEN ? AND ? ORDER BY s.at,s.id""",
            (p.name, since, now),
        )
    else:
        rows = db.execute(
            """SELECT id,at,outcome,calls,reserve,NULL FROM samples
               WHERE target=? AND at BETWEEN ? AND ? ORDER BY at,id""",
            (p.name, since, now),
        )
    runs = complete = calls = priced = unconfirmed = blocked = 0
    overrun_runs = overrun_calls = extra = 0
    peak = full_peak = last_overrun = None
    for sid, at, outcome, count, reserve, payload in rows:
        check(type(sid) is int and sid > 0 and type(at) is int and 0 <= at <= now)
        check(type(count) is int and 0 <= count <= p.case.calls)
        check(type(reserve) is int and reserve == count * p.reserve)
        blocked += outcome == "budget"
        if not count:
            # A series can stop at the UTC day boundary before its first turn.
            if payload is not None:
                checked_observations(p, parse_json(payload), 0)
            continue
        runs += 1
        calls += count
        if payload is None:
            unconfirmed += p.audit is not None
            continue
        observations = checked_observations(p, parse_json(payload), count)
        unconfirmed += len(observations) < count
        prices = []
        over = 0
        for r in observations:
            if r["cost_status"] != "ok":
                continue
            units = billing._units(r["expected_usd"])
            prices.append(units)
            if units > p.reserve * _MICRO:
                over += 1
                extra += billing.extra_micros(r["expected_usd"], p.reserve)
        priced += len(prices)
        if over:
            overrun_runs += 1
            overrun_calls += over
            last_overrun = {"sample": sid, "at": at}
        if prices:
            peak = max(peak or 0, max(prices))
        if (
            outcome == "ok"
            and count == len(prices) == p.case.calls
            and all(r["success"] is True for r in observations)
        ):
            complete += 1
            full_peak = max(full_peak or 0, max(prices))
    if not p.audit or version == 1:
        status = "no_audit"
    elif p.audit.tariff is None:
        status = "no_tariff"
    elif not runs:
        status = "no_history"
    elif not complete:
        status = "no_complete_runs"
    else:
        status = "complete" if complete == runs else "partial"
    return {
        "coverage": status,
        "runs": runs,
        "complete_priced_runs": complete,
        "unconfirmed_runs": unconfirmed,
        "reserved_calls": calls,
        "priced_calls": priced,
        "budget_skips": blocked,
        "overrun_runs": overrun_runs,
        "overrun_calls": overrun_calls,
        "overrun_guard_usd": usd(extra),
        "last_overrun": last_overrun,
        "peak_usd": billing._format(peak),
        "complete_peak_usd": billing._format(full_peak),
    }


def today_status(db, schedule, now, version):
    row = db.execute("SELECT * FROM daily WHERE day=?", (now // 86400,)).fetchone()
    if row:
        # A day already initialized in the ledger cannot run with a different pair of limits.
        check(row["max_calls"] == schedule.calls and row["budget"] == schedule.budget)
    calls = row["calls"] if row else 0
    reserve = row["reserve"] if row else 0
    extra = row["extra"] if row and version == 2 else 0
    check(all(type(n) is int and n >= 0 for n in (calls, reserve, extra)))
    return {
        "reserved_calls": calls,
        "reserve_usd": usd(reserve),
        "extra_guard_usd": usd(extra),
        "remaining_calls": max(0, schedule.calls - calls),
        "remaining_usd": usd(max(0, schedule.budget - reserve - extra)),
        "over_budget": reserve + extra > schedule.budget or calls > schedule.calls,
    }


def review(db, schedule, since, now):
    """Compare one schedule with its ledger inside the caller's read-only transaction."""
    mode, version = db.execute("SELECT mode,version FROM kya_monitor").fetchone()
    check(mode in ("simulate", "send") and version in (1, 2) and since <= now)
    plan = schedule.plan()
    today = today_status(db, schedule, now, version)
    targets = []
    projected_probes = []
    for p, item in zip(schedule.probes, plan["targets"], strict=True):
        stored = db.execute("SELECT signature FROM targets WHERE target=?", (p.name,)).fetchone()
        check(stored is not None and stored["signature"] == p.signature)
        history = _history(db, p, since, now, version)
        # Only a complete series can support a suggestion. The budget stress test also
        # protects against a larger, known cost from an interrupted or failed series.
        peak = history["peak_usd"]
        full = history["complete_peak_usd"]
        projected = max(p.reserve, _padded(billing._units(peak))) if peak is not None else p.reserve
        suggested = max(p.reserve, _padded(billing._units(full))) if full is not None else None
        calls = item["planned_calls_per_day"]
        upper = item["max_calls_per_day"]
        projected_probes.append(replace(p, reserve=projected))
        alerts = []
        if history["overrun_calls"]:
            alerts.append("reserve_overrun")
        if history["budget_skips"]:
            alerts.append("budget_skip")
        if projected > p.reserve:
            alerts.append("increase_reserve")
        if suggested is not None and projected > suggested:
            alerts.append("partial_peak")
            suggested = None
        if projected * p.case.calls > schedule.budget:
            alerts.append("run_exceeds_budget")
            suggested = None
        targets.append(
            {
                "target": p.name,
                "case": p.case.name,
                "calls_per_run": p.case.calls,
                **history,
                "reserve_usd_per_call": usd(p.reserve),
                "suggested_reserve_usd_per_call": usd(suggested) if suggested is not None else None,
                "projected_reserve_usd_per_call": usd(projected),
                "planned_calls_per_day": calls,
                "max_calls_per_day": upper,
                "reserve_per_day_usd": item["reserve_per_day_usd"],
                "projected_per_day_usd": usd(calls * projected),
                "additional_per_day_usd": usd(calls * (projected - p.reserve)),
                "projected_max_per_day_usd": usd(upper * projected),
                "alerts": alerts,
            }
        )
    # Keep weekday grouping and delayed-slot bounds identical to the monitor plan.
    projection = replace(schedule, probes=tuple(projected_probes)).plan()
    planned, maximum = projection["planned_reserve_usd"], projection["max_reserve_usd"]
    return {
        "mode": mode,
        "at": now,
        "since": since,
        "margin_pct": MARGIN_PCT,
        "today": today,
        "plan": {
            k: plan[k]
            for k in (
                "daily_calls",
                "daily_budget_usd",
                "planned_calls",
                "max_calls_per_day",
                "planned_reserve_usd",
                "max_reserve_usd",
                "would_exceed_budget",
                "could_exceed_budget",
            )
        },
        "projection": {
            "fully_priced": all(t["coverage"] == "complete" for t in targets),
            "planned_reserve_usd": planned,
            "max_reserve_usd": maximum,
            "shortfall_usd": usd(billing.extra_micros(planned, schedule.budget)),
            "max_shortfall_usd": usd(billing.extra_micros(maximum, schedule.budget)),
            "call_shortfall": max(0, plan["planned_calls"] - schedule.calls),
            "max_call_shortfall": max(0, plan["max_calls_per_day"] - schedule.calls),
            "would_exceed_budget": projection["would_exceed_budget"],
            "could_exceed_budget": projection["could_exceed_budget"],
        },
        "targets": targets,
    }
