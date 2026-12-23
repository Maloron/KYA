"""Pure UTC scheduling for KYA. No storage, transport or credential resolution."""

from . import billing, cadence, cadence_run

FORMAT = "kya.service/1"
_FIELDS = {"format", "targets", "monthly_budget_usd", "monthly_calls", "grace_sec"}
_SCHEDULE = {"enabled", "daily_hours", "weekly_hour"}
_DAY = 86_400


def _check(ok):
    if not ok:
        raise ValueError("Проверьте настройки расписания и месячные лимиты KYA.")


def _cadence(rows):
    return {
        "format": cadence.FORMAT,
        "targets": [{k: v for k, v in row.items() if k not in _SCHEDULE} for row in rows],
    }


def _hour(value):
    return type(value) is int and 0 <= value <= 23


def parse(settings):
    """Upgrade a cadence document or validate service settings, including disabled rows."""
    _check(isinstance(settings, dict))
    if settings.get("format") == cadence.FORMAT:
        rows = cadence.parse(settings)
    else:
        _check(settings.get("format") == FORMAT and settings.keys() <= _FIELDS)
        targets = settings.get("targets")
        _check(isinstance(targets, list) and 1 <= len(targets) <= 1000)
        _check(all(isinstance(row, dict) for row in targets))
        rows = cadence.parse(_cadence(targets))

    for row, source in zip(rows, settings["targets"], strict=True):
        enabled = source.get("enabled", True)
        hours = source.get("daily_hours", list(cadence._HOURS))
        weekly = source.get("weekly_hour", cadence._WEEKLY_HOUR)
        _check(type(enabled) is bool and _hour(weekly))
        _check(isinstance(hours, list) and len(hours) == 3 and all(map(_hour, hours)))
        _check(len(set(hours)) == 3)
        row.update(enabled=enabled, daily_hours=sorted(hours), weekly_hour=weekly)

    budget = settings.get("monthly_budget_usd")
    calls = settings.get("monthly_calls")
    grace = settings.get("grace_sec", 900)
    if budget is not None:
        # A monthly limit can have more whole digits than an individual cadence rate.
        _check(billing._units(budget) > 0 and len(budget.partition(".")[2]) <= cadence._DIGITS)
    _check(calls is None or (type(calls) is int and calls > 0))
    _check(type(grace) is int and 1 <= grace <= 3600)
    return {
        "format": FORMAT,
        "targets": rows,
        "monthly_budget_usd": budget,
        "monthly_calls": calls,
        "grace_sec": grace,
    }


def plan(settings, month, *, include_onboarding=False, margin_pct=20):
    """Compare scheduled costs and the optional reserve separately with monthly limits."""
    config = parse(settings)
    enabled = [row for row in config["targets"] if row["enabled"]]
    # cadence requires one row. Reuse its calendar and option validation even when paused.
    result = cadence.plan(
        _cadence(enabled or config["targets"][:1]),
        month,
        include_onboarding=include_onboarding,
        margin_pct=margin_pct,
    )
    if not enabled:
        empty = cadence._monthly([], 0, result["days"], int(include_onboarding), margin_pct)
        empty["blocks"] = {key: cadence._Cost().document() for key in result["summary"]["blocks"]}
        result.update(targets=[], providers=[], summary=empty)

    summary = result["summary"]
    total = summary["total"]
    calls, budget = config["monthly_calls"], config["monthly_budget_usd"]
    limit = billing._units(budget) if budget is not None else None
    excess_calls = calls is not None and total["calls"] > calls
    excess_usd = limit is not None and billing._units(total["usd"]) > limit
    result.update(
        monthly_budget_usd=budget,
        monthly_calls=calls,
        calls_exceed_budget=excess_calls,
        usd_exceeds_budget=excess_usd,
        reserve_exceeds_budget=limit is not None and billing._units(summary["reserve_usd"]) > limit,
        would_exceed_budget=excess_calls or excess_usd,
    )
    return result


def events(settings, date, *, onboarding=False):
    """Move cadence tasks to configured UTC hours without changing workloads or prices."""
    config = parse(settings)
    enabled = {row["id"]: row for row in config["targets"] if row["enabled"]}
    if not enabled:
        # Validate date and onboarding without creating execution steps.
        cadence.events(_cadence(config["targets"][:1]), date, onboarding=onboarding)
        return []
    tasks = cadence_run.tasks(_cadence(enabled.values()), date, onboarding=onboarding)
    if onboarding:
        return tasks
    for event in tasks:
        row = enabled[event["target"]]
        if event["kind"] == "daily":
            slot = cadence._HOURS.index(int(event["at"][11:13]))
            hour = row["daily_hours"][slot]
        else:
            hour = row["weekly_hour"]
        event["at"] = f"{date}T{hour:02d}:00:00Z"
        event["id"] = f"{row['id']}:{event['kind']}:{event['at']}"
    return sorted(tasks, key=lambda event: (event["at"], event["target"], event["kind"]))


def next_slots(settings, now: int):
    """First daily and weekly UTC slots at or after the given Unix second."""
    _check(type(now) is int)
    result = []
    for row in parse(settings)["targets"]:
        if not row["enabled"]:
            continue
        # Unix epoch was Thursday (Monday = 0). A slot exactly at now is still due.
        weekly = (row["weekday"] - 3) * _DAY + row["weekly_hour"] * 3600
        result.append(
            {
                "target": row["id"],
                "daily": now + min((hour * 3600 - now) % _DAY for hour in row["daily_hours"]),
                "weekly": now + (weekly - now) % (7 * _DAY),
            }
        )
    return result
