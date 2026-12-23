"""Calendar and USD forecast for offline planning. No live targets, keys or transport."""

import calendar
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date as Date

from . import baseline, billing, contract, extended, identity, quality
from .common import label
from .fingerprint_flow import SAMPLES

FORMAT = "kya.cadence/1"
_HOURS = (0, 8, 16)
_WEEKLY_HOUR = 4
_DIGITS = 12
_CALLS = {case.name: case.calls for case in extended.profile("extended")}
_RATES = {"daily_usd", "api_usd", "quality_usd", "dubias_usd"}
_REQUIRED = _RATES | {"id", "provider", "model", "api", "cases"}
_ALLOWED = _REQUIRED | {"daily_case", "weekday", "api_max_tokens", "dubias_max_tokens"}


def _check(ok):
    if not ok:
        raise ValueError("Проверьте параметры расписания и цены проверок.")


def parse(config):
    """Validate labels, task lists and rates. A missing Dubias price must be explicit null."""
    _check(
        isinstance(config, dict) and config.keys() == {"format", "targets"} and config["format"] == FORMAT
    )
    rows = config["targets"]
    _check(isinstance(rows, list) and 1 <= len(rows) <= 1000)
    ids, targets = set(), []
    for row in rows:
        _check(isinstance(row, dict) and _REQUIRED <= row.keys() <= _ALLOWED)
        name = row["id"]
        _check(baseline.valid_tag(name) and name != "reference" and name not in ids)
        ids.add(name)
        _check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", label(row["provider"])))
        identity._model(row["model"])
        _check(row["api"] in contract.APIS)
        if row["api"] == "gemini":
            _check(re.fullmatch(r"(?:google/)?[a-zA-Z0-9][a-zA-Z0-9_.-]*", row["model"]))
        cases = row["cases"]
        _check(isinstance(cases, list) and 1 <= len(cases) <= len(_CALLS))
        _check(all(isinstance(case, str) and case in _CALLS for case in cases))
        _check(len(set(cases)) == len(cases))
        for field in ("api_max_tokens", "dubias_max_tokens"):
            if field in row:
                _check(type(row[field]) is int and 1 <= row[field] <= 8192)
        _check("dubias_max_tokens" not in row or row["dubias_usd"] is not None)
        day = row.get("weekday", 0)
        daily = row.get("daily_case", "text.sse")
        _check(type(day) is int and 0 <= day <= 6 and daily in ("text.json", "text.sse"))
        for field in _RATES:
            if field == "dubias_usd" and row[field] is None:
                continue
            _check(billing._units(row[field], _DIGITS) > 0)
        targets.append(dict(row, cases=list(cases), weekday=day, daily_case=daily))
    return targets


@dataclass(frozen=True)
class _Cost:
    calls: int = 0
    units: int = 0

    def __add__(self, other):
        return _Cost(self.calls + other.calls, self.units + other.units)

    def __mul__(self, n):
        return _Cost(self.calls * n, self.units * n)

    def document(self):
        return {"calls": self.calls, "usd": billing._format(self.units, _DIGITS)}


def _daily(row):
    return {"daily": _Cost(_CALLS[row["daily_case"]], billing._units(row["daily_usd"], _DIGITS))}


def _expanded(row):
    """Weekly checks and onboarding always use the same workload and unit rates."""
    dubias = _Cost()
    if row["dubias_usd"] is not None:
        dubias = _Cost(SAMPLES, billing._units(row["dubias_usd"], _DIGITS)) * identity.MIN_RUNS
    return {
        "api": _Cost(sum(_CALLS[c] for c in row["cases"]), billing._units(row["api_usd"], _DIGITS)),
        "quality": _Cost(len(quality.TASKS), billing._units(row["quality_usd"], _DIGITS)),
        "dubias": dubias,
    }


def _monthly(rows, first, days, onboarding, margin):
    daily_runs = days * len(_HOURS)
    weekly_runs = covered = 0
    blocks = defaultdict(_Cost)
    weekly = initial = _Cost()
    for row in rows:
        count = days // 7 + ((row["weekday"] - first) % 7 < days % 7)
        weekly_runs += count
        covered += row["dubias_usd"] is not None
        blocks["daily"] += _daily(row)["daily"] * daily_runs
        for kind, cost in _expanded(row).items():
            weekly += cost * count
            initial += cost * onboarding
            blocks[kind] += cost * (count + onboarding)
    recurring = blocks["daily"] + weekly
    total = recurring + initial
    # Apply the margin once per reported scope and round the reserve upwards.
    reserve = (total.units * (100 + margin) + 99) // 100
    return {
        "target_count": len(rows),
        "dubias_targets": covered,
        "daily_runs": daily_runs * len(rows),
        "weekly_runs": weekly_runs,
        "onboarding_runs": onboarding * len(rows),
        "daily": blocks["daily"].document(),
        "weekly": weekly.document(),
        "onboarding": initial.document(),
        "recurring": recurring.document(),
        "total": total.document(),
        "reserve_usd": billing._format(reserve, _DIGITS),
        "blocks": {kind: cost.document() for kind, cost in blocks.items()},
    }


def plan(config, month, *, include_onboarding=False, margin_pct=20):
    """Price a whole UTC month, with an optional additional onboarding run per target."""
    _check(isinstance(month, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}", month))
    _check(type(include_onboarding) is bool and type(margin_pct) is int and 0 <= margin_pct <= 1000)
    start = Date.fromisoformat(month + "-01")
    first, days = calendar.monthrange(start.year, start.month)
    settings = first, days, int(include_onboarding), margin_pct
    rows = parse(config)
    targets = []
    groups = defaultdict(list)
    for row in rows:
        groups[row["provider"]].append(row)
        details = {key: value for key, value in row.items() if key not in _RATES}
        targets.append({**details, **_monthly([row], *settings)})
    providers = [{"provider": key, **_monthly(groups[key], *settings)} for key in sorted(groups)]
    return {
        "format": "kya.cadence.plan/1",
        "mode": "plan",
        "month": month,
        "days": days,
        "include_onboarding": include_onboarding,
        "margin_pct": margin_pct,
        "targets": targets,
        "providers": providers,
        "summary": _monthly(rows, *settings),
    }


def events(config, date, *, onboarding=False):
    """Return one UTC day's recurring slots or just the separately requested onboarding."""
    _check(isinstance(date, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date))
    _check(type(onboarding) is bool)
    day = Date.fromisoformat(date)
    result = []
    for row in parse(config):
        slots = [(0, "onboarding")] if onboarding else [(hour, "daily") for hour in _HOURS]
        if not onboarding and row["weekday"] == day.weekday():
            slots.append((_WEEKLY_HOUR, "weekly"))
        for hour, kind in slots:
            at = f"{date}T{hour:02d}:00:00Z"
            blocks = _daily(row) if kind == "daily" else _expanded(row)
            result.append(
                {
                    "id": f"{row['id']}:{kind}:{at}",
                    "target": row["id"],
                    "provider": row["provider"],
                    "model": row["model"],
                    "api": row["api"],
                    "kind": kind,
                    "at": at,
                    **sum(blocks.values(), _Cost()).document(),
                    "blocks": {key: cost.document() for key, cost in blocks.items()},
                }
            )
    return sorted(result, key=lambda event: (event["at"], event["target"]))


def describe(result):
    lines = [
        f"## План KYA на {result['month']} · {result['days']} дн. · UTC",
        "",
        "Короткая проверка ежедневно в 00:00, 08:00 и 16:00 UTC.",
        "Расширенная проверка раз в неделю в 04:00 UTC.",
        "Суммы в USD рассчитаны по заданным ценам. Запросов к моделям не было.",
        "Цена API покрывает весь список сценариев, качество — 8 задач. Цена Dubias указана за 3 вызова,",
        "в расширенной проверке три такие серии. Считаем резерв по ценам без проверки наличия эталонов.",
        "",
        "| Поставщик | Dubias / маршруты | Короткие | Еженедельные | Регулярно | "
        "Подключение | Запросы | Всего | С запасом " + str(result["margin_pct"]) + "% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [*result["providers"], result["summary"]]:
        lines.append(
            f"| {row.get('provider', 'Итого')} | {row['dubias_targets']}/{row['target_count']} | "
            f"{row['daily']['usd']} | {row['weekly']['usd']} | {row['recurring']['usd']} | "
            f"{row['onboarding']['usd']} | {row['total']['calls']} | {row['total']['usd']} | "
            f"{row['reserve_usd']} |"
        )
    if not result["include_onboarding"]:
        lines.extend(["", "Разовая проверка при подключении в этот расчёт не входит."])
    return "\n".join(lines)
