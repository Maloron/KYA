"""Join saved API, fingerprint and benchmark evidence. Never call or disable a provider."""

import time
from pathlib import Path

from . import bank, baseline, cadence, core, hosting, identity, quality, quality_evidence
from .baseline import _check
from .live import FIXED

_ACTIONS = {
    "SUSPECTED_SUBSTITUTION": "Повторите на закреплённом маршруте и прямом контроле. Подмена не доказана.",
    "RECHECK_IDENTITY": "Повторите Dubias с тем же банком и проверьте площадку.",
    "QUALITY_DROP": "Повторное снижение качества. Сравните с независимым контролем.",
    "API_DIFF": "Воспроизведите указанные сценарии с теми же параметрами на прямом API.",
    "WATCH": "Есть отдельные ошибки. Повторите проверку качества.",
    "INCONCLUSIVE": "Проверьте полноту, время и сопоставимость эталонов.",
    "CONSISTENT": "Расхождений в проверенных сценариях не обнаружено.",
}


def _binding(docs, banks):
    first = docs[0]
    run = first["run"]
    tag = run.get("route_tag")
    _check(baseline.valid_tag(tag) and tag != "reference", "Для trust нужен отчёт с --route-tag.")
    ids = {x["id"] for data in banks for ref in data["entries"] for x in ref["runs"]}
    modes = set()
    for doc in docs:
        current = doc["run"]
        _check(current["id"] not in ids, "Один отчёт нельзя учитывать дважды.")
        ids.add(current["id"])
        _check(
            doc["model"] == first["model"]
            and doc["api"] == first["api"]
            and all(current.get(k) == run.get(k) for k in ("route_tag", "route_hash", "platform")),
            "Нужны отчёты одной модели, API, площадки и маршрута.",
        )
        mode = current.get("auth_mode", "bearer" if doc["api"] in ("chat", "responses") else None)
        _check(
            mode is None or mode == "bearer" or (mode == "native" and doc["api"] in ("messages", "gemini"))
        )
        modes.add(mode or doc["plan"].get("fingerprint", {}).get("auth_mode"))
        if "fingerprint" in doc["plan"]:
            modes.add(doc["plan"]["fingerprint"].get("auth_mode"))
    _check(len(modes - {None}) <= 1, "Отличается способ авторизации.")
    return modes.pop() if len(modes) == 1 else None


def _quality(doc, mode, config, db, directory, now):
    if config is None:
        return {"status": "NO_DATA"}
    run = doc["run"]
    q = quality_evidence.read(config, db, run["route_tag"], directory=directory, now=now, max_age_days=15)
    _check(
        q["model"] == doc["model"]
        and q["api"] == doc["api"]
        and q.pop("_route_hash") == run["route_hash"]
        and q.pop("_auth_mode") == mode,
        "Проверка качества относится к другому маршруту или способу авторизации.",
    )
    return q


def _controls(data, first):
    fields = ("source", "upstream_api", "route_tag", "route_hash")
    return {
        r["platform"]: (tuple(r.get(k) for k in fields), _control_mode(r))
        for r in data["entries"]
        if (r["model"], r["api"]) == (first["model"], first["api"])
    }


def _control_mode(entry):
    if entry["api"] in ("chat", "responses"):
        return "bearer"
    if entry["source"] == "official":
        return "native"
    return entry.get("auth_mode", entry.get("fingerprint", {}).get("auth_mode"))


def _api_signal(rows, reports):
    # A pass on another compatible platform or a flaky scenario cannot corroborate identity.
    matched = [p for p, r in rows.items() if set(r["counts"]) == {"MATCH"}]
    diffs = set()
    common = None
    for row in rows.values():
        failures = {item["scenario"] for item in row["rows"] if item["verdict"] == "DIFF"}
        diffs.update(failures)
        failures -= {item["scenario"] for item in row["rows"] if item["verdict"] != "DIFF"}
        common = failures if common is None else common & failures
    # A contemporary paired reference takes precedence over a historical pass.
    blocked = set()
    # A quota error in HTTP 200, a gateway conversion or a refusal says nothing about model identity.
    semantic = {
        "wrong_receipt",
        "incorrect_value",
        "wrong_tool",
        "wrong_history_answer",
        "wrong_image_answer",
        "wrong_pdf_answer",
        "invalid_arguments",
        "schema_mismatch",
    }
    nonsemantic = set()
    formats = {}
    for doc in reports:
        for item in doc["rows"]:
            if item["target"] != "candidate":
                continue
            name = item["scenario"]
            relevant = semantic
            if doc["api"] == "messages" and name in core.MESSAGES_TOOL_STREAMS:
                relevant = {"wrong_tool", "invalid_arguments", "wrong_receipt"}
                if form := item.get("tool_input_format"):
                    counts = formats.setdefault(name, {})
                    counts[form] = counts.get(form, 0) + 1
            if item["status"] != "PASS" and (item["reason"] not in relevant or set(item["http"]) != {200}):
                nonsemantic.add(name)
        if "reference" in doc["plan"]["targets"]:
            if "reference" not in core.active_targets(doc["plan"]):
                blocked.update(doc["plan"]["scenarios"])
                continue
            direct = baseline._observation(doc, "reference")[2]
            for name, check in baseline._observation(doc, "candidate")[2].items():
                if direct[name]["status"] != "PASS" or direct[name]["settings"] != check["settings"]:
                    blocked.add(name)
    if blocked:
        matched = []
        common = (common or set()) - blocked
    status = "MATCH" if matched else "DIFF" if common else "PARTIAL" if rows else "NO_REFERENCE"
    return {
        "status": status,
        "matches": sorted(matched),
        "differences": sorted(diffs),
        "paired_unconfirmed": sorted(blocked),
        "common_failures": sorted(common or ()),
        "identity_evidence": sorted((common or set()) - nonsemantic),
        **({"tool_input_formats": formats} if formats else {}),
        "counts": {p: r["counts"] for p, r in rows.items()},
    }


def assess(
    data,
    reports,
    *,
    fp_bank=None,
    fp_reports=None,
    config=None,
    db=None,
    schedule=None,
    directory=Path("."),
    routes_verified=False,
    max_age_days=30,
):
    """Compare one recent batch. Three fingerprint runs may be separate from a single API run."""
    _check((config is None) == (db is None), "Для качества задайте настройки и журнал вместе.")
    return _assess(
        data,
        reports,
        fp_bank=fp_bank,
        fp_reports=fp_reports,
        routes_verified=routes_verified,
        max_age_days=max_age_days,
        schedule=schedule,
        read_quality=lambda first, mode, now: _quality(first, mode, config, db, directory, now),
    )


def _assess(
    data, reports, *, fp_bank, fp_reports, routes_verified, max_age_days, read_quality, schedule=None
):
    """CLI and scheduled jobs share the same validation, comparisons and decision rules."""
    _check(bool(reports) and all(d["plan"]["scenarios"] for d in reports), "Нужны проверки API.")
    opts = {"routes_verified": routes_verified, "max_age_days": max_age_days}
    api = bank.compare(data, reports, **opts)
    docs = list(reports)
    fp_data = data if fp_bank is None else fp_bank
    if fp_reports is not None:
        _check(
            fp_reports
            and not any("fingerprint" in d["plan"] for d in reports)
            and all("fingerprint" in d["plan"] and not d["plan"]["scenarios"] for d in fp_reports),
            "Передайте отдельные серии --fingerprint-only или общий отчёт.",
        )
        docs.extend(fp_reports)
    else:
        fp_reports = reports if "fingerprint" in reports[0]["plan"] else ()
    _check(fp_bank is None or fp_reports, "Нет отчётов Dubias.")
    fp = bank.compare(fp_data, fp_reports, **opts) if fp_reports else None
    if fp_bank is not None:
        # A separate bank may complement, but never override, evidence on the same pair.
        pair = api["model"], api["api"]
        refs = [r for r in data["entries"] if (r["model"], r["api"]) == pair]
        fp_refs = [r for r in fp_bank["entries"] if (r["model"], r["api"]) == pair]
        _check(
            not any("fingerprint" in r for r in refs) and not any(r["scenarios"] for r in fp_refs),
            "Для двух банков разделите эталоны API и Dubias. Для общего укажите только --bank.",
        )
        api_ids = {x["id"] for r in data["entries"] for x in r["runs"]}
        _check(
            not any(x["id"] in api_ids for r in fp_bank["entries"] for x in r["runs"]),
            "Два банка содержат общие прогоны.",
        )
    mode = _binding(docs, [data, fp_data])
    first = docs[0]
    now = int(time.time())
    q = read_quality(first, mode, now)
    if schedule is not None:
        target = next((t for t in cadence.parse(schedule) if t["id"] == first["run"]["route_tag"]), None)
        _check(
            target and (target["model"], target["api"]) == (api["model"], api["api"]),
            "Маршрут, модель или API отсутствуют в плане.",
        )
        _check(
            set(target["cases"]) == first["plan"]["scenarios"].keys(),
            "Нужны все сценарии расширенной проверки из плана.",
        )
        _check(target["dubias_usd"] is not None or not fp_reports, "Серии Dubias не входят в этот план.")
        _check(q.get("case", "quality.json") == "quality.json", "В плане качества нужен quality.json.")
        if "api_max_tokens" in target:
            _check(
                all(
                    cap == target["api_max_tokens"]
                    for d in reports
                    for name, cap in d["limits"].items()
                    if name.partition(".")[0] not in FIXED
                ),
                "Лимит токенов API отличается от плана.",
            )
        if "dubias_max_tokens" in target:
            _check(
                all(
                    d["plan"]["fingerprint"]["max_tokens"] == target["dubias_max_tokens"]
                    for d in fp_reports
                ),
                "Лимит токенов Dubias отличается от плана.",
            )
    timestamps = [baseline._date(d["run"]["at"]).timestamp() for d in docs]
    fresh = min(timestamps) >= now - 86400
    if q.get("at") is not None and q["at"] < now - 86400:
        q["status"] = "STALE"
    hint = baseline._hosting(docs, "candidate")
    declared = first["run"].get("platform")
    expected = declared or (None if hint == "unknown" else hint.removesuffix("_possible"))
    conflict = hint == "conflicting" or bool(declared and hint not in ("unknown", f"{declared}_possible"))
    direct = [d for d in docs if "reference" in core.active_targets(d["plan"])]
    conflict |= baseline._hosting(direct, "reference") != "unknown"

    def relevant(result):
        return {r["platform"]: r for r in result["results"] if not expected or r["platform"] == expected}

    a = relevant(api)
    b = relevant(fp) if fp else {}
    checks = _api_signal(a, reports)
    signal = identity.summarize(fp_reports) if fp_reports else {}
    scored = signal.get("scored", 0)
    verdict = signal.get("verdict", "NO_DATA")
    complete = scored >= identity.MIN_RUNS and scored == len(fp_reports) and mode is not None
    fp_matches = {p for p, r in b.items() if r["fingerprint"] == "MATCH"}
    left, right = _controls(data, first), _controls(fp_data, first)
    shared = {
        p
        for p in a.keys() & b.keys()
        if left[p] == right[p] and left[p][1] == mode and b[p]["scored"] == b[p]["runs"]
    }
    aligned = sorted(fp_matches.intersection(checks["matches"], shared))
    # Suppress escalation across clouds and when even one relevant control is missing or stale.
    repeated = (
        complete
        and verdict == "REPEATED_SIGNAL"
        and hosting.NATIVE[api["api"]] in shared
        and a.keys() == b.keys() == shared
        and all(r["counts"].get("MATCH") or checks["identity_evidence"] for r in a.values())
        and not checks["paired_unconfirmed"]
        and all(r["fingerprint"] == "DIFFERENT_LEADER" for r in b.values())
        and hint == "unknown"
        and expected in (None, hosting.NATIVE[api["api"]])
    )
    drop = q["status"] == "DROP"
    diff = checks["status"] == "DIFF"
    if not fresh or conflict:
        decision = "INCONCLUSIVE"
    elif repeated and (drop or checks["identity_evidence"]):
        decision = "SUSPECTED_SUBSTITUTION"
    elif drop:
        decision = "QUALITY_DROP"
    elif diff:
        decision = "API_DIFF"
    elif (
        signal.get("alternatives")
        or verdict == "AMBIGUOUS"
        or (fp_matches and checks["matches"] and not aligned)
    ):
        decision = "RECHECK_IDENTITY"
    elif q["status"] == "WATCH" or (
        q["status"] in ("WEAK_REFERENCE", "LEARNING") and q["correct"] < quality.MIN_STABLE
    ):
        decision = "WATCH"
    elif complete and verdict == "CONSISTENT" and aligned and q["status"] == "STABLE":
        decision = "CONSISTENT"
    else:
        decision = "INCONCLUSIVE"
    return {
        "format": "kya.trust/1",
        "target": first["run"]["route_tag"],
        "model": api["model"],
        "api": api["api"],
        "status": decision,
        "schedule_checked": schedule is not None,
        "action": _ACTIONS[decision],
        "fresh": fresh,
        "hosting_hint": hint,
        "hosting_conflict": conflict,
        "aligned": aligned,
        "api_checks": checks,
        "quality": q,
        "fingerprint": {
            "verdict": verdict,
            "scored": scored,
            "runs": len(fp_reports),
            "alternatives": signal.get("alternatives", {}),
            **({"possible_redirect": signal["possible_redirect"]} if "possible_redirect" in signal else {}),
            "controls": {p: r["fingerprint"] for p, r in b.items()},
            "control_status": {p: r["status"] for p, r in b.items()},
        },
        "controls": {p: r["status"] for p, r in a.items()},
    }


def describe(result):
    api, fp, q = result["api_checks"], result["fingerprint"], result["quality"]
    return "\n".join(
        [
            f"## {result['target']} · {result['model']} · {result['api']}",
            f"**{result['status']}** · {result['action']}",
            f"- API · {api['status']} · общие ошибки — {', '.join(api['common_failures']) or 'нет'}",
            *(
                f"- {name} · {core.TOOL_INPUT_FORMAT[form]} · прогонов — {n}"
                for name, counts in api.get("tool_input_formats", {}).items()
                for form, n in counts.items()
                if form != "object"
            ),
            f"- Dubias · {fp['verdict']} · оценено {fp['scored']}/{fp['runs']} · контроль — {fp['controls'] or 'нет'}",
            *(
                [f"- {identity._redirect_note(fp['possible_redirect'])}"]
                if fp.get("possible_redirect")
                else []
            ),
            f"- Качество · {q['status']} · верно {q.get('correct', 0)}/{q.get('graded', 0)}",
            f"- Совпадения API и отпечатка на одной площадке · {', '.join(result['aligned']) or 'нет'}",
            f"- {hosting.LABELS[result['hosting_hint']]} · данные за сутки — {'да' if result['fresh'] else 'нет'}",
        ]
    )
