"""Plan paired fingerprint follow-ups from local reports. No SDK, key or network."""

from collections import Counter, defaultdict

from . import catalog, identity
from .fingerprint_flow import SAMPLES
from .monitor_config import check, integer, micros, usd


def _need(s, group, native):
    if s["no_reference"]:
        return "NO_REFERENCE", 0
    if s["verdict"] == "AMBIGUOUS":
        return "REVIEW_CONFLICT", 0
    if not s["alternatives"]:
        return ("NO_SIGNAL" if s["scored"] else "NO_SCORE"), 0
    if s["bank_binding"] != "sha256" or s["auth_mode"] == "unknown":
        return "VERIFY_SETTINGS", 0
    for doc in group:
        for info in doc["plan"].get("by_target", {}).values():
            if info.get("chat_policy") == "gateway_only" or "excluded/native_chat" in info["skip"].values():
                return "VERIFY_REFERENCE", 0
    if (s["model"], s["api"]) not in native:
        return "VERIFY_REFERENCE", 0
    # Never authorize a retry after an incomplete call from a saved report.
    if s["skipped"] or s["unscored"] or s["control_missing"]:
        return "CHECK_INCOMPLETE", 0
    if 0 < s["paired_top1"] < s["runs"]:
        return "SELECT_WINDOW", 0
    if s["paired_top1"] != s["runs"]:
        return "FRESH_PAIRS", identity.MIN_RUNS
    remaining = max(0, identity.MIN_RUNS - s["runs"])
    return ("COMPLETE_PAIRS" if remaining else "INVESTIGATE"), remaining


def plan(reports, *, max_calls, budget_usd, candidate_usd, reference_usd):
    """Apply a single cap to all new calls. Per-call bounds must cover every model in the batch."""
    calls = integer(max_calls, 1, 10**7)
    budget = micros(budget_usd)
    pair_cost = SAMPLES * (micros(candidate_usd) + micros(reference_usd))
    check(1 <= len(reports) <= 100)
    grouped = defaultdict(list)
    for doc in reports:
        grouped[doc["run"]["route_tag"], doc["model"], doc["api"]].append(doc)
    rows = []
    ids = set()
    native = {
        (r.id, r.api)
        for r in catalog.load_catalog().entries
        if r.chat_policy != "gateway_only" and "text" in r.check
    }
    aliases = defaultdict(list)
    for (tag, model, api), group in sorted(grouped.items()):
        s, binding = identity._window(group, ids)
        reason, pairs = _need(s, group, native)
        rows.append(
            {
                "route_tag": tag,
                "model": model,
                "api": api,
                "max_tokens": s["max_tokens"],
                "auth_mode": s["auth_mode"],
                "runs": s["runs"],
                "paired_top1": s["paired_top1"],
                "signals": sum(s["alternatives"].values()),
                "verdict": s["verdict"],
                "reason": reason,
                "pairs_needed": pairs,
                "calls_needed": 2 * SAMPLES * pairs,
                "reserve_needed_usd": usd(pairs * pair_cost),
            }
        )
        aliases[(binding[1], api)].append(rows[-1])
    for matches in aliases.values():
        if len(matches) > 1:
            for row in matches:
                if row["pairs_needed"]:
                    row.update(
                        reason="VERIFY_ALIAS", pairs_needed=0, calls_needed=0, reserve_needed_usd=usd(0)
                    )
    # Prefer the smallest complete follow-up. Never split one window across the cap.
    rows.sort(key=lambda r: (r["pairs_needed"] or 100, -r["signals"]))
    used = spent = 0
    for row in rows:
        pairs = row["pairs_needed"]
        if not pairs:
            row["action"] = "HOLD"
        elif used + row["calls_needed"] > calls or spent + pairs * pair_cost > budget:
            row["action"] = "DEFER"
        else:
            row["action"] = "PLAN"
            used += row["calls_needed"]
            spent += pairs * pair_cost
    return {
        "format": "kya.recheck/1",
        "mode": "plan",
        "max_calls": calls,
        "budget_usd": usd(budget),
        "reserve_per_pair_usd": usd(pair_cost),
        "planned_calls": used,
        "planned_reserve_usd": usd(spent),
        "remaining_calls": calls - used,
        "remaining_usd": usd(budget - spent),
        "counts": dict(Counter(r["action"] for r in rows)),
        "targets": rows,
    }


def describe(result):
    lines = [
        "## План повторной проверки Dubias",
        "",
        (
            f"Запланировано {result['planned_calls']} из {result['max_calls']} вызовов. "
            f"Резерв {result['planned_reserve_usd']} из {result['budget_usd']} USD. Отправок нет."
        ),
        "",
        "| Маршрут | Модель | API | Решение | Основание | Нужно пар | Нужно USD |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for row in result["targets"]:
        lines.append(
            "| {route_tag} | {model} | {api} | {action} | {reason} | {pairs_needed} | {reserve_needed_usd} |".format(
                **row
            )
        )
    lines.extend(
        ["", "Одна пара включает три запроса на проверяемое подключение и три на прямой контроль."]
    )
    return "\n".join(lines)
