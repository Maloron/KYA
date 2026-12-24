"""Private, offline reference sets. The caller chooses trusted controls; reports never prove hosting."""

import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from . import baseline, catalog, contract, core, evidence, extended, hosting, identity, reasoning
from .baseline import _check
from .fingerprint import _ALIASES
from .live import FIXED

FORMAT = "kya.bank/1"
PLATFORMS = hosting.PLATFORMS
_CASES = {c.name: c for c in extended.profile("extended")}


def _key(entry):
    return entry["model"], entry["api"], entry["platform"]


def _platform(source, api, declared, supplied):
    if source == "official":
        native = hosting.NATIVE[api]
        _check(declared in (None, native) and supplied in (None, native))
        return native
    _check(source == "gateway")
    _check(declared is None or supplied in (None, declared), "Площадка противоречит метке отчёта.")
    name = supplied if supplied is not None else declared
    _check(name in PLATFORMS, "Нужна разрешённая площадка контроля. Укажите --platform для старого файла.")
    return name


def _runs(rows, minimum):
    _check(isinstance(rows, list) and len(rows) >= minimum, "Недостаточно независимых прогонов.")
    _check(all(set(r) == {"id", "at"} and re.fullmatch("[0-9a-f]{32}", r["id"]) for r in rows))
    _check(len({r["id"] for r in rows}) == len(rows), "Один и тот же прогон указан дважды.")
    dates = [baseline._date(r["at"]) for r in rows]
    _check(len(set(dates)) == len(rows), "Совпадает время прогонов.")
    return min(dates)


def _settings(api, name, settings, source):
    case = _CASES[name]
    cap = settings["limit"]
    group = name.partition(".")[0]
    _check(type(cap) is int and (cap == FIXED[group] if group in FIXED else 1 <= cap <= 8192))
    fields = {"limit"}
    if case.stream:
        fields.add("profile")
        _check(
            settings["profile"] == "strict"
            or (settings["profile"] == "litellm" and api in ("chat", "responses") and source == "gateway")
        )
    if group == "reasoning":
        fields.add("mode")
        mode = settings["mode"]
        _check(mode == "none" or api in reasoning.MODE_APIS.get(mode, ()))
    if "reasoning_effort" in settings:
        fields.add("reasoning_effort")
        _check(api == "chat" and catalog.uses_tools(name) and settings["reasoning_effort"] == "none")
    _check(set(settings) == fields)


def _validate_fp(fp, model, api, size, first, source):
    _check(set(fp) == {"bank_sha256", "bank", "model", "auth_mode", "max_tokens", "leaders"})
    _check(re.fullmatch("[0-9a-f]{64}", fp["bank_sha256"]))
    _check(baseline._date(fp["bank"]) <= first)
    _check(identity._model(fp["model"]) in (model, _ALIASES.get(model)))
    _check(fp["auth_mode"] == "bearer" or (api in ("messages", "gemini") and fp["auth_mode"] == "native"))
    if source == "official" and api in ("messages", "gemini"):
        _check(fp["auth_mode"] == "native")
    _check(type(fp["max_tokens"]) is int and 1 <= fp["max_tokens"] <= 8192)
    _check(all(identity._model(k) and type(n) is int and n > 0 for k, n in fp["leaders"].items()))
    _check(sum(fp["leaders"].values()) <= size)


def _validate(entry):
    """Reject unexpected material rather than importing raw fields from a legacy file."""
    fields = {"format", "contract", "source", "model", "api", "platform", "scenarios", "runs"}
    _check(entry["format"] == baseline.FORMAT and entry["contract"] in baseline.READABLE_CONTRACTS)
    model, api, platform = _key(entry)
    _check(identity._model(model) and api in contract.APIS and platform in PLATFORMS)
    _platform(entry["source"], api, platform, None)
    if "upstream_api" in entry:
        fields.add("upstream_api")
        _check(entry["source"] == "gateway" and entry["upstream_api"] in contract.APIS)
    if entry["source"] == "gateway":
        fields.update(("route_tag", "route_hash"))
        if "auth_mode" in entry:
            fields.add("auth_mode")
            mode = entry["auth_mode"]
            _check(mode == "bearer" or (mode == "native" and api in ("gemini", "messages")))
            _check(entry.get("fingerprint", {}).get("auth_mode", mode) == mode)
        _check(baseline.valid_tag(entry["route_tag"]) and entry["route_tag"] != "reference")
        _check(re.fullmatch("[0-9a-f]{64}", entry["route_hash"]))
    first = _runs(entry["runs"], baseline.MIN_RUNS)
    size = len(entry["runs"])
    if "fingerprint" in entry:
        fields.add("fingerprint")
        _validate_fp(entry["fingerprint"], model, api, size, first, entry["source"])
        if not entry["scenarios"]:
            _check(sum(entry["fingerprint"]["leaders"].values()) >= baseline.MIN_RUNS)
    _check(set(entry) == fields and (entry["scenarios"] or "fingerprint" in entry))
    limits = {entry["fingerprint"]["max_tokens"]} if "fingerprint" in entry else set()
    for name, row in entry["scenarios"].items():
        _check(name in _CASES and set(row) <= {"settings", "confirmed", "counts", "tool_input_formats"})
        baseline._validate_counts(entry, name, row, size)
        _settings(api, name, row["settings"], entry["source"])
        if name.partition(".")[0] not in FIXED:
            limits.add(row["settings"]["limit"])
    _check(len(limits) <= 1, "Разные лимиты ответа внутри одного прогона.")


def _index(data):
    _check(set(data) == {"format", "entries"} and data["format"] == FORMAT)
    _check(isinstance(data["entries"], list) and data["entries"])
    result, ids, routes = {}, set(), set()
    for entry in data["entries"]:
        _validate(entry)
        k = _key(entry)
        _check(k not in result, "Повторяется комбинация модели, площадки и API.")
        if entry["source"] == "gateway":
            route = (k[:2], entry["route_tag"])
            _check(route not in routes, "У разных площадок должны быть разные метки маршрута.")
            routes.add(route)
        result[k] = entry
        for run in entry["runs"]:
            _check(run["id"] not in ids, "Один прогон использован в нескольких эталонах.")
            ids.add(run["id"])
    return result


def _read(doc, side):
    plan, run = doc["plan"], doc["run"]
    _check(side in core.active_targets(plan), "В отчёте нет нужной стороны.")
    _check(identity._model(doc["model"]) and doc["api"] in contract.APIS)
    if side == "candidate":
        _check("same_endpoint" not in run, "Проверяемый адрес совпадает с прямым API.")
        _check(
            run.get("platform") is None or run["platform"] in PLATFORMS, "Эта площадка исключена из банка."
        )
    stamp = {"id": run["id"], "at": run["at"]}
    if "candidate" not in plan["targets"]:
        _check("platform" not in run and "auth_mode" not in plan.get("fingerprint", {}))
    if "fingerprint" not in plan:
        evidence.validate_plan(doc)
    elif side == "candidate":
        _check("route_tag" in run, "Для Dubias запишите отчёт live с --route-tag.")
    checks = baseline._observation(doc, side)[2] if plan["scenarios"] else {}
    return stamp, checks


def _series(docs, side):
    planned = ["fingerprint" in d["plan"] for d in docs]
    if not any(planned):
        return None, None
    _check(all(planned), "В части прогонов нет сопоставимой серии Dubias.")
    window, (meta, _, sha) = identity._window(docs, set(), target=side)
    if not sha or not meta["bank_model"] or meta["auth_mode"] == "unknown":
        return None, window
    leaders = dict(window["alternatives"])
    if window["top1"]:
        leaders[meta["bank_model"]] = window["top1"]
    series = {
        "bank_sha256": sha,
        "bank": meta["bank"],
        "model": meta["bank_model"],
        "auth_mode": meta["auth_mode"],
        "max_tokens": meta["max_tokens"],
        "leaders": dict(sorted(leaders.items())),
    }
    return series, window


def _build_group(docs, side, platform):
    observations = [_read(doc, side) for doc in docs]
    _check(len({doc["run"]["contract"] for doc in docs}) == 1, "Не смешивайте версии проверок.")
    stamps, checks = zip(*observations)
    _runs(list(stamps), baseline.MIN_RUNS)
    gateway = side == "candidate"
    if any(checks):
        entry = baseline.build(
            docs, gateway_control=gateway, control_platform=platform if gateway else None
        )
    else:
        hint = baseline._hosting(docs, side)
        _check(
            hint in ("unknown", f"{platform}_possible"), "Признаки в ответах противоречат площадке эталона."
        )
        first = docs[0]
        entry = {
            "format": baseline.FORMAT,
            "contract": first["run"]["contract"],
            "model": first["model"],
            "api": first["api"],
            "source": "gateway" if gateway else "official",
            "runs": list(stamps),
            "scenarios": {},
        }
        if gateway:
            for field in ("route_tag", "route_hash"):
                _check(len({d["run"][field] for d in docs}) == 1, "Разные контрольные маршруты.")
                entry[field] = first["run"][field]
            modes = {d["run"].get("auth_mode") for d in docs}
            _check(len(modes) == 1)
            if "auth_mode" in first["run"]:
                entry["auth_mode"] = first["run"]["auth_mode"]
    entry["platform"] = platform
    series, window = _series(docs, side)
    _check(
        not window or series or window["verdict"] == "NO_REFERENCE",
        "Для эталона Dubias нужны модель, SHA-256 и способ авторизации.",
    )
    if series:
        _check(
            not window["control_missing"]
            and window["control_top1"] == window["controls"]
            and window["hosting"]["reference"] == "unknown",
            "Проверьте прямой контроль Dubias в парных отчётах.",
        )
        entry["fingerprint"] = series
    _check(
        entry["scenarios"] or (series and sum(series["leaders"].values()) >= baseline.MIN_RUNS),
        "Для отдельного эталона Dubias нужны три оценённые серии одного банка с SHA-256.",
    )
    return entry


def build(
    *,
    reports=(),
    baselines=(),
    gateway_control=False,
    platform=None,
    upstream_api=None,
    extend=None,
    replace=False,
):
    """Build a new, immutable JSON snapshot. Replacing a key never pools separate cohorts."""
    _check(bool(reports) != bool(baselines))
    _check(not replace or extend is not None)
    _check(not gateway_control or reports, "Для готового эталона источник уже указан.")
    index = _index(extend) if extend is not None else {}
    groups = defaultdict(list)
    source = "gateway" if gateway_control else "official"
    for doc in reports:
        declared = doc["run"].get("platform") if gateway_control else None
        name = _platform(source, doc["api"], declared, platform)
        groups[doc["model"], doc["api"], name].append(doc)
    additions = [
        _build_group(docs, "candidate" if gateway_control else "reference", key[2])
        for key, docs in groups.items()
    ]
    for ref in baselines:
        name = _platform(ref["source"], ref["api"], ref.get("platform"), platform)
        _check("fingerprint" not in ref, "Загрузите серии Dubias из исходных отчётов live.")
        additions.append({**ref, "platform": name})
    seen = set()
    for entry in additions:
        if upstream_api is not None:
            _check(entry.get("upstream_api", upstream_api) == upstream_api)
            entry["upstream_api"] = upstream_api
        _validate(entry)
        key = _key(entry)
        _check(
            key not in seen and (key not in index or replace),
            "Эталон для этой модели, площадки и API уже есть. Для обновления используйте --extend и --replace.",
        )
        seen.add(key)
        index[key] = entry
    result = {"format": FORMAT, "entries": [index[k] for k in sorted(index)]}
    _index(result)
    return result


def _detail(entry):
    return {
        "model": entry["model"],
        "platform": entry["platform"],
        "api": entry["api"],
        "upstream_api": entry["api"]
        if entry["source"] == "official"
        else entry.get("upstream_api", "unknown"),
        "source": entry["source"],
        "runs": len(entry["runs"]),
        "first": min(baseline._date(r["at"]) for r in entry["runs"]).isoformat(),
        "confirmed": sum(r["confirmed"] for r in entry["scenarios"].values()),
        "scenarios": len(entry["scenarios"]),
        "scored": sum(entry.get("fingerprint", {}).get("leaders", {}).values()),
    }


def inventory(data):
    entries = _index(data)
    return {"format": "kya.bank.inventory/1", "entries": [_detail(entries[k]) for k in sorted(entries)]}


def _fingerprints(ref, candidate, window):
    if not ref or not candidate:
        return "NO_EVIDENCE"
    if any(ref[k] != candidate[k] for k in ("bank_sha256", "bank", "model", "max_tokens", "auth_mode")):
        return "NOT_COMPARABLE"
    if window["verdict"] == "AMBIGUOUS":
        return "AMBIGUOUS"
    if window["control_missing"]:
        return "INSUFFICIENT"
    for series in (ref, candidate):
        if sum(series["leaders"].values()) < baseline.MIN_RUNS:
            return "INSUFFICIENT"
    if len(ref["leaders"]) != 1 or len(candidate["leaders"]) != 1 or ref["model"] not in ref["leaders"]:
        return "AMBIGUOUS"
    return "MATCH" if ref["leaders"].keys() == candidate["leaders"].keys() else "DIFFERENT_LEADER"


def _compare_one(ref, run, observations, series, window, conflict, cutoff, verified):
    result = {
        **_detail(ref),
        "rows": [],
        "counts": {},
        "fingerprint": "NO_EVIDENCE",
        "reference_leaders": dict(ref.get("fingerprint", {}).get("leaders", {})),
    }
    if min(baseline._date(r["at"]) for r in ref["runs"]) < cutoff or any(
        baseline._date(stamp["at"]) < cutoff for stamp, _ in observations
    ):
        return dict(result, status="STALE")
    if ref["source"] == "gateway":
        if ref["route_tag"] == run.get("route_tag"):
            return dict(result, status="SAME_ROUTE")
        if not run.get("route_hash") or (ref["route_hash"] == run["route_hash"] and not verified):
            return dict(result, status="VERIFY_ROUTES")
        if "auth_mode" in ref and ref["auth_mode"] != run.get("auth_mode", (series or {}).get("auth_mode")):
            return dict(result, status="NO_COMPARABLE", fingerprint="NOT_COMPARABLE")
    fp = _fingerprints(ref.get("fingerprint"), series, window)
    # A legacy Google control can itself carry a redirected ID, even for a Vertex candidate.
    redirect = identity.possible_redirect(ref["model"], ref["model"], ref["platform"])
    if fp == "MATCH" and redirect:
        result["reference_redirect"] = redirect
        fp = "AMBIGUOUS"
    if conflict and window:
        fp = "AMBIGUOUS"
    result["fingerprint"] = fp
    counts = Counter()
    for i, (_, checks) in enumerate(observations, 1):
        if ref["scenarios"]:
            rows = baseline._compare(ref, checks, False)["rows"]
        else:
            rows = [
                {"scenario": name, "status": check["status"], "verdict": "NO_EVIDENCE"}
                for name, check in sorted(checks.items())
            ]
        for row in rows:
            counts[row["verdict"]] += 1
            result["rows"].append({"run": i, **row})
    result["counts"] = dict(counts)
    result["compared"] = counts["MATCH"] + counts["DIFF"]
    result["total"] = sum(counts.values())
    if counts["DIFF"]:
        status = "DIFF"
    elif conflict or fp in ("DIFFERENT_LEADER", "AMBIGUOUS"):
        status = "REVIEW"
    elif (counts and set(counts) != {"MATCH"}) or ((window or "fingerprint" in ref) and fp != "MATCH"):
        status = "PARTIAL" if counts["MATCH"] or fp == "MATCH" else "NO_COMPARABLE"
    elif counts["MATCH"] or fp == "MATCH":
        status = "MATCH"
    else:
        status = "NO_COMPARABLE"
    return dict(result, status=status)


def compare(data, reports, *, routes_verified=False, max_age_days=30):
    """Compare every platform, including ties. No platform is inferred from shared passing checks."""
    index = _index(data)
    _check(type(routes_verified) is bool)
    _check(reports and type(max_age_days) is int and 1 <= max_age_days <= 3650)
    first = reports[0]
    run = first["run"]
    model, api = first["model"], first["api"]
    observations = [_read(doc, "candidate") for doc in reports]
    _runs([stamp for stamp, _ in observations], 1)
    _check(len(reports) == 1 or run.get("route_tag"), "Для нескольких отчётов нужна одна метка маршрута.")
    settings = [{k: v["settings"] for k, v in checks.items()} for _, checks in observations]
    for doc, params in zip(reports, settings):
        _check(doc["run"]["contract"] == run["contract"], "Не смешивайте версии проверок.")
        _check(
            doc["model"] == model and doc["api"] == api and params == settings[0],
            "Укажите отчёты одной модели, API и настроек.",
        )
        _check(
            all(
                run.get(k) == doc["run"].get(k)
                for k in ("route_tag", "route_hash", "platform", "auth_mode")
            ),
            "Проверяемые отчёты относятся к разным маршрутам.",
        )
    series, window = _series(reports, "candidate")
    hint = baseline._hosting(reports, "candidate")
    conflict = hint == "conflicting" or bool(
        run.get("platform") and hint not in ("unknown", f"{run['platform']}_possible")
    )
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    ids = {stamp["id"] for stamp, _ in observations}
    results = []
    for key in sorted(index):
        if key[:2] != (model, api):
            continue
        ref = index[key]
        _check(not ids.intersection(x["id"] for x in ref["runs"]), "Прогон уже использован для эталона.")
        results.append(
            _compare_one(ref, run, observations, series, window, conflict, cutoff, routes_verified)
        )
    matches = [r["platform"] for r in results if r["status"] == "MATCH"]
    states = {r["status"] for r in results}
    if matches:
        status = "MULTIPLE_MATCHES" if len(matches) > 1 else "MATCH"
    elif not results:
        status = "NO_REFERENCE"
    else:
        status = next((k for k in ("REVIEW", "PARTIAL", "DIFF") if k in states), "NO_COMPARABLE")
    result = {
        "format": "kya.bank.comparison/1",
        "model": model,
        "api": api,
        "status": status,
        "runs": len(reports),
        "matches": matches,
        "platform": "unknown",
        "hosting_hint": hint,
        "hosting_conflict": conflict,
        "leaders": series["leaders"] if series else {},
        "results": results,
    }
    if window and "possible_redirect" in window:
        result["possible_redirect"] = window["possible_redirect"]
    return result


def describe(result):
    if "entries" in result:
        lines = [
            "# Эталоны KYA",
            "",
            "| Модель | API клиента | API поставщика | Площадка | Источник | Прогоны | Подтверждено | Серии Dubias |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
        for entry in result["entries"]:
            lines.append(
                "| {model} | {api} | {upstream_api} | {platform} | {source} | {runs} | {confirmed}/{scenarios} | {scored} |".format(
                    **entry
                )
            )
        return "\n".join(lines)
    if not result["results"]:
        return f"# KYA · {result['model']} · {result['api']}\n\n**NO_REFERENCE** · Нет эталона для этой модели и API."
    lines = [
        f"# KYA · {result['model']} · {result['api']}",
        "",
        f"**{result['status']}** · Площадок в сравнении — {len(result['results'])}.",
        "Совпадение проверок не подтверждает площадку или подлинность модели.",
        "Проверьте противоречивые признаки площадки."
        if result["hosting_conflict"]
        else f"По данным ответа {hosting.LABELS[result['hosting_hint']]}.",
        "",
        "| Площадка | API поставщика | Источник | Вывод | Совпало | Различий | Сопоставимо / всего | Dubias |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    notes = []
    if redirect := result.get("possible_redirect"):
        notes.append(f"- {identity._redirect_note(redirect)}")
    if result["leaders"]:
        notes.append(f"- Лидеры Dubias у проверяемого подключения — {_leaders(result['leaders'])}.")
    for row in result["results"]:
        counts = row["counts"]
        coverage = f"{row['compared']}/{row['total']}" if row.get("total") else "—"
        lines.append(
            f"| {row['platform']} | {row['upstream_api']} | {row['source']} | {row['status']} | {counts.get('MATCH', 0)} | "
            f"{counts.get('DIFF', 0)} | {coverage} | {row['fingerprint']} |"
        )
        if row["reference_leaders"]:
            notes.append(f"- Лидеры Dubias у {row['platform']} — {_leaders(row['reference_leaders'])}.")
        if redirect := row.get("reference_redirect"):
            notes.append(f"- Эталон {row['platform']} · {identity._redirect_note(redirect)}")
        for check in row["rows"]:
            if check["run"] == 1 and (
                missing := check.get("reference_tool_input_formats", {}).get("missing")
            ):
                notes.append(
                    f"- {row['platform']} · {check['scenario']} · эталон без `input` в начале блока — {missing} из {row['runs']} прогонов."
                )
            if check.get("tool_input_format") in ("missing", "invalid"):
                notes.append(
                    f"- {row['platform']} · {check['run']} · {check['scenario']} · "
                    + core.TOOL_INPUT_FORMAT[check["tool_input_format"]]
                )
            if check["verdict"] != "MATCH":
                notes.append(
                    f"- {row['platform']} · {check['run']} · {check['scenario']} · {check['verdict']}"
                )
    return "\n".join(lines + [""] + notes)


def _leaders(counts):
    total = sum(counts.values())
    return ", ".join(f"{name} ({n}/{total})" for name, n in sorted(counts.items()))
