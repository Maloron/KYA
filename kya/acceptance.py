"""Check application requirements and supplier promises against one saved live report."""

import re
from collections import Counter

from . import baseline, catalog, contract, extended, reasoning
from .common import label
from .core import TOOL_INPUT_FORMAT
from .evidence import validate_plan
from .live import FIXED

FORMAT = "kya.acceptance/1"
_GROUPS = ("required", "promised")
_RESULTS = ("FAIL", "INCONCLUSIVE", "PASS")
_REASONS = {
    "passed": "Проверка пройдена",
    "failed": "Условие проверки не выполнено",
    "not_sent": "План без отправки",
    "no_cases": "Нет проверок API",
    "version": "Другая версия проверок",
    "unknown_scenario": "Неизвестный сценарий",
    "model": "Другая модель",
    "api": "Другой API",
    "target": "Нет нужной стороны",
    "route": "Маршрут не совпал или не указан",
    "settings": "Отличаются настройки проверки",
    "missing": "Нет в плане",
    "excluded": "Матрица исключила проверку",
    "unknown": "Матрица не подтверждает применимость",
    "stopped": "Проверки этой стороны остановлены",
    "skipped": "Проверка пропущена",
    "access": "Нет доступа",
    "quota": "Ограничение оплаты или частоты",
    "unavailable": "Сервис недоступен или адрес не подтверждён",
    "transport": "Нет ответа от API",
    "insufficient": "Ответ не позволяет сделать вывод",
    "legacy_stream": "Повторите старую проверку потока в новой версии KYA",
}


def _check(ok):
    if not ok:
        raise ValueError


def _settings(config):
    _check(
        config.keys() - {"route_tag", "route_hash", "settings"}
        == {"format", "model", "api", "target", *_GROUPS}
    )
    api, target = config["api"], config["target"]
    _check(config["format"] == FORMAT and target in ("reference", "candidate") and api in contract.APIS)
    label(config["model"])
    if "route_tag" in config:
        _check(target == "candidate" and baseline.valid_tag(config["route_tag"]))
    if "route_hash" in config:
        _check("route_tag" in config and re.fullmatch("[a-f0-9]{64}", config["route_hash"]))
    for group in _GROUPS:
        names = config[group]
        _check(
            isinstance(names, list) and len(names) <= 100 and len({label(n) for n in names}) == len(names)
        )
    settings = {
        "max_tokens": 2048,
        "stream_profile": "strict",
        "reasoning_mode": "effort" if api in ("chat", "responses") else "budget",
        "tool_effort": "default",
    }
    options = config.get("settings", {})
    _check(options.keys() <= settings.keys())
    settings.update(options)
    cap, profile = settings["max_tokens"], settings["stream_profile"]
    _check(type(cap) is int and 1 <= cap <= 8192)
    _check(
        profile == "strict"
        or (profile == "litellm" and target == "candidate" and api in ("chat", "responses"))
    )
    _check(api in reasoning.MODE_APIS.get(settings["reasoning_mode"], ()))
    _check(settings["tool_effort"] == "default" or (api == "chat" and settings["tool_effort"] == "none"))
    return settings


def _evidence(config, report, known):
    _check(type(report["sent"]) is bool)
    if not report["sent"]:
        return "not_sent", {}
    run, plan = report["run"], report["plan"]
    if run["format"] != baseline.LIVE or run["contract"] not in baseline.READABLE_CONTRACTS:
        return "version", {}
    if not plan["scenarios"].keys() <= known:
        return "unknown_scenario", {}
    if not plan["scenarios"]:
        return "no_cases", {}
    checks = validate_plan(report)
    for key in ("model", "api"):
        if config[key] != report[key]:
            return key, {}
    side = config["target"]
    if side not in plan["targets"]:
        return "target", {}
    if any(key in config and config[key] != run.get(key) for key in ("route_tag", "route_hash")):
        return "route", {}
    return None, {
        r["scenario"]: (r, checks.get(side, {}).get(r["scenario"]))
        for r in report["rows"]
        if r["target"] == side
    }


def _outcome(name, row, check, settings):
    if row["status"] == "SKIPPED":
        reason = row["reason"]
        if reason.startswith("excluded/"):
            return "excluded"
        if reason.startswith(("unknown/", "unknown_")):
            return "unknown"
        return "stopped" if reason == "target_stopped" else "skipped"
    actual = check["settings"]
    if (
        (name.partition(".")[0] not in FIXED and actual["limit"] != settings["max_tokens"])
        or ("profile" in actual and actual["profile"] != settings["stream_profile"])
        or ("mode" in actual and actual["mode"] != settings["reasoning_mode"])
        or (
            catalog.uses_tools(name)
            and actual.get("reasoning_effort", "default") != settings["tool_effort"]
        )
    ):
        return "settings"
    if row["status"] == "PASS":
        return "passed"
    if check.get("legacy_stream_failure"):
        return "legacy_stream"
    if len(row["http"]) < row["calls"]:
        return "transport"
    code = row["http"][-1]
    if code in (401, 403, 407) or row["reason"] == "upstream_access":
        return "access"
    if code in (402, 429) or row["reason"] == "upstream_quota":
        return "quota"
    if row["reason"] in ("upstream_request", "upstream_unknown"):
        return "insufficient"
    if (
        code in (404, 408, 425, 499)
        or code >= 500
        or 300 <= code < 400
        or row["reason"] == "upstream_error"
    ):
        return "unavailable"
    return "failed" if row["status"] == "FAIL" else "insufficient"


def _summary(values):
    counts = Counter(v for v in values if v != "NOT_REQUIRED")
    verdict = next((v for v in _RESULTS if counts[v]), "NOT_REQUIRED")
    return {"verdict": verdict, "counts": {v: counts[v] for v in _RESULTS}}


def evaluate(config, report):
    """Only bundled scenario names and fixed verdicts, reasons or format labels may reach the output."""
    try:
        settings = _settings(config)
        known = {case.name for case in extended.profile("extended")}
        mismatch, observed = _evidence(config, report, known)
        rows = []
        for name in dict.fromkeys(config["required"] + config["promised"]):
            row = {"scenario": name if name in known else None}
            if name not in known:
                reason = "unknown_scenario"
            elif mismatch or name not in observed:
                reason = mismatch or "missing"
            else:
                raw, check = observed[name]
                reason = _outcome(name, raw, check, settings)
                if check and "tool_input_format" in check:
                    row["tool_input_format"] = check["tool_input_format"]
            verdict = {"passed": "PASS", "failed": "FAIL"}.get(reason, "INCONCLUSIVE")
            row["reason"] = reason
            for group in _GROUPS:
                row[group] = verdict if name in config[group] else "NOT_REQUIRED"
                if name not in known and name in config[group]:
                    row[group + "_index"] = config[group].index(name) + 1
            rows.append(row)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError):
        raise ValueError("Проверьте условия приёмки и формат отчёта live.") from None
    groups = {g: _summary(row[g] for row in rows) for g in _GROUPS}
    verdict = _summary(result["verdict"] for result in groups.values())["verdict"]
    return {"format": "kya.acceptance-result/1", "verdict": verdict, **groups, "rows": rows}


def describe(result):
    lines = [f"## Приёмка API · {result['verdict']}", ""]
    for key, title in (("required", "Приложение"), ("promised", "Обещания поставщика")):
        counts = result[key]["counts"]
        lines.append(
            f"- {title} · {result[key]['verdict']} · пройдено {counts['PASS']}/{sum(counts.values())}"
        )
    if result["rows"]:
        lines += ["", "| Сценарий | Приложение | Поставщик | Причина |", "|---|---|---|---|"]
    for row in result["rows"]:
        name = row["scenario"] or ", ".join(
            f"{g} №{row[g + '_index']}" for g in _GROUPS if g + "_index" in row
        )
        detail = _REASONS[row["reason"]]
        if "tool_input_format" in row:
            detail += " · " + TOOL_INPUT_FORMAT[row["tool_input_format"]]
        lines.append(f"| {name} | {row['required']} | {row['promised']} | {detail} |")
    return "\n".join(lines)
