"""Build reusable behavioral evidence from trusted local live reports. Never call a model."""

import hashlib
import json
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import contract, extended, hosting, reasoning
from .catalog import uses_tools
from .common import label
from .core import MESSAGES_TOOL_STREAMS, TOOL_INPUT_FORMAT, active_targets

LIVE = "kya.live/1"
FORMAT = "kya.baseline/1"
# Bump when scenarios, protocol validation or request parameter semantics change.
CONTRACT = "kya.checks/2"
READABLE_CONTRACTS = ("kya.checks/1", CONTRACT)
STATES = ("PASS", "FAIL", "INCONCLUSIVE", "SKIPPED")
MIN_RUNS = 3


class EvidenceError(ValueError):
    """Only fixed messages may be shown. Reports may contain untrusted strings."""


def _check(condition, message="Некорректный отчёт или другая версия проверок."):
    if not condition:
        raise EvidenceError(message)


def valid_tag(tag):
    try:
        return bool(re.fullmatch(r"[a-z][a-z0-9-]{0,31}", label(tag)))
    except ValueError:
        return False


def stamp(tag, gateway):
    run = {
        "format": LIVE,
        "contract": CONTRACT,
        "id": uuid.uuid4().hex,
        "at": datetime.now(timezone.utc).isoformat(),
    }
    if tag:
        # Distinguish aliases and hosts without retaining a key, URL or model alias.
        identity = [gateway.host.rstrip("."), gateway.port or 443, gateway.path, gateway.model]
        run["route_tag"] = tag
        run["route_hash"] = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return run


def _date(value):
    _check(isinstance(value, str))
    if value.endswith("Z"):  # Python 3.10 needs an explicit UTC offset.
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    _check(dt.tzinfo is not None and dt <= datetime.now(timezone.utc), "Проверьте время в отчёте.")
    return dt


def _hosting(reports, side):
    """Combine checked API and Dubias signals on one side only. Older reports have no hints."""
    signals = set()
    for report in reports:
        if "hosting" not in report:
            continue
        observations = report["hosting"]
        _check(isinstance(observations, dict) and set(observations) == set(active_targets(report["plan"])))
        item = observations[side]
        _check(isinstance(item, dict) and set(item) == {"api", "fingerprint"})
        tag = report["run"].get("route_tag", side) if side == "candidate" else side
        api_ok = sum(r["http"].count(200) for r in report["rows"] if r["target"] == side)
        fp_ok = sum(r["statuses"].count(200) for r in report.get("scores", []) if r["tag"] == tag)
        signals.update(hosting.checked_signals(item["api"], api_ok))
        signals.update(hosting.checked_signals(item["fingerprint"], fp_ok))
    return hosting.summarize(signals)


def _tool_format(row, version, check):
    """Only a decoded first tool turn can supply evidence about tool behaviour."""
    is_tool = row["api"] == "messages" and row["scenario"] in MESSAGES_TOOL_STREAMS
    if not is_tool:
        _check("tool_input_format" not in row)
        return
    calls, codes, reason = row["calls"], row["http"], row["reason"]
    argument_error = reason in ("invalid_arguments", "wrong_tool", "wrong_order")
    if argument_error:
        _check(codes == [200] and row["status"] == "FAIL")
    if reason == "wrong_receipt":
        _check(codes == [200, 200] and row["status"] == "FAIL")
    if version != CONTRACT:
        _check("tool_input_format" not in row)
        if calls == 1 and reason == "invalid_stream" and row["status"] == "FAIL":
            # A strict v1 decoder could stop before it had enough evidence to test the tool.
            check["legacy_stream_failure"] = True
        return
    form = row.get("tool_input_format")
    if "tool_input_format" in row:
        _check(isinstance(form, str) and form in TOOL_INPUT_FORMAT and codes and codes[0] == 200)
        if form == "invalid":
            _check(row["status"] == "FAIL" and calls == 1 and reason == "invalid_stream")
        check["tool_input_format"] = form
    if calls == 2 or argument_error:
        _check(form in ("object", "missing"))


def _observation(report, target):
    _check(report.get("sent") is True and "run" in report, "Нужен JSON от live --send новой версии.")
    run = report["run"]
    _check(run["format"] == LIVE and run["contract"] in READABLE_CONTRACTS)
    _check(re.fullmatch(r"[a-f0-9]{32}", run["id"]))
    api, model = report["api"], label(report["model"])
    _check(api in contract.APIS)
    plan = report["plan"]
    _check(plan["targets"] in (["reference"], ["candidate"], ["reference", "candidate"]))
    _check(
        target in plan["targets"], "У отчёта нет нужной стороны. Проверьте источник и параметры запуска."
    )
    _check(target in active_targets(plan), "Матрица пропустила все сценарии этой стороны.")
    _check(report["reference"] == ("reference" if len(plan["targets"]) == 2 else None))
    expected = {(side, name) for side in plan["targets"] for name in plan["scenarios"]}
    actual = [(row["target"], row["scenario"]) for row in report["rows"]]
    _check(set(actual) == expected and len(actual) == len(expected))
    api_calls = sum(row["calls"] for row in report["rows"])
    extra_calls = extra_limit = 0
    if "fingerprint" in plan:
        fp = plan["fingerprint"]
        extra_limit = fp["max_calls"]
        active = active_targets(plan)
        _check(extra_limit == (3 * len(active) if fp["available"] else 0))
        series = report.get("scores", [])
        _check(isinstance(series, list) and len(series) <= len(active))
        for sample in series:
            codes = sample["statuses"]
            _check(sample["model"] == fp["model"] and isinstance(codes, list) and 1 <= len(codes) <= 3)
            _check(all(v is None or (type(v) is int and 100 <= v <= 599) for v in codes))
            extra_calls += len(codes)
    _check(type(report["calls"]) is int and report["calls"] == api_calls + extra_calls)
    _check(0 < api_calls <= plan["max_calls"] - extra_limit and extra_calls <= extra_limit)
    _check(
        "candidate" in plan["targets"] or not {"route_tag", "route_hash", "same_endpoint"}.intersection(run)
    )
    meta = {"model": model, "api": api, "source": "official" if target == "reference" else "gateway"}
    if target == "candidate" and "route_tag" in run:
        _check(valid_tag(run["route_tag"]) and re.fullmatch(r"[a-f0-9]{64}", run["route_hash"]))
        meta.update(route_tag=run["route_tag"], route_hash=run["route_hash"])
        if "auth_mode" in run:
            auth = run["auth_mode"]
            _check(auth == "bearer" or (auth == "native" and api in ("messages", "gemini")))
            _check(plan.get("fingerprint", {}).get("auth_mode", auth) == auth)
            meta["auth_mode"] = auth
        if "platform" in run:
            _check(run["platform"] in hosting.PLATFORMS)
            meta["platform"] = run["platform"]
    info = plan.get("by_target", {}).get(target, {})
    if "catalog" in plan:
        _check(info["model"] == model and info["api"] == api)
    mode = info.get("mode") or ("effort" if api in ("chat", "responses") else "budget")
    _check(mode == "none" or api in reasoning.MODE_APIS.get(mode, ()))
    profile = plan.get("stream_profiles", {}).get(target, "strict")
    _check(
        profile == "strict"
        or (profile == "litellm" and api in ("chat", "responses") and target == "candidate")
    )
    cases = {s.name: s for s in extended.profile("extended")}
    checks = {}
    for row in report["rows"]:
        if row["target"] != target:
            continue
        name, status = row["scenario"], row["status"]
        case = cases[name]
        _check(name not in checks and row["api"] == api and row["model"] == model)
        _check(status in STATES and plan["scenarios"][name] == case.calls)
        limit = report["limits"][name]
        _check(type(limit) is int and (limit == -1 if case.rejection else 1 <= limit <= 8192))
        calls, codes = row["calls"], row["http"]
        _check(type(calls) is int and 0 <= calls <= case.calls and isinstance(codes, list))
        _check(len(codes) <= calls and all(type(code) is int and 100 <= code <= 599 for code in codes))
        _check((calls == 0) == (status == "SKIPPED"))
        if status != "PASS":
            _check(isinstance(row["reason"], str) and row["reason"])
        if status == "FAIL":
            _check(len(codes) == calls and all(s == 200 for s in codes[:-1]))
            _check(
                codes[-1] < 500
                and not 300 <= codes[-1] < 400
                and codes[-1] not in (401, 402, 403, 407, 408, 429)
            )
        if name in info.get("skip", {}):
            _check(status == "SKIPPED")
        if status == "PASS":
            _check(calls == case.calls and row["reason"] is None)
            _check(codes in ([400], [422]) if case.rejection else codes == [200] * calls)
        settings = {"limit": limit}
        if case.stream:
            if status != "SKIPPED":
                _check(row.get("stream_profile", "strict") == profile)
            settings["profile"] = profile
        if name.startswith("reasoning."):
            settings["mode"] = mode
        if info.get("chat_policy") == "tools_effort_none" and uses_tools(name):
            _check(api == "chat")
            settings["reasoning_effort"] = "none"
        checks[name] = {"settings": settings, "status": status}
        _tool_format(row, run["contract"], checks[name])
    _check(checks and checks.keys() == plan["scenarios"].keys() == report["limits"].keys())
    return meta, {"id": run["id"], "at": _date(run["at"]).isoformat()}, checks


def build(reports, *, gateway_control=False, control_platform=None):
    """All runs must be independent and use the same model, API, cases and settings."""
    _check(len(reports) >= MIN_RUNS, "Для эталона нужны минимум три отдельных прогона.")
    _check(control_platform is None or (gateway_control and control_platform in hosting.PLATFORMS))
    runs, scenarios = [], {}
    source = None
    version = None
    for report in reports:
        meta, run, checks = _observation(report, "candidate" if gateway_control else "reference")
        version = version or report["run"]["contract"]
        _check(report["run"]["contract"] == version, "Не смешивайте версии проверок в одном эталоне.")
        if gateway_control:
            _check("route_tag" in meta, "Для контроля через шлюз нужна метка --route-tag при запуске live.")
            _check("same_endpoint" not in report["run"], "Адрес шлюза совпадает с прямым API.")
            if control_platform:
                _check(meta.setdefault("platform", control_platform) == control_platform)
        elif "candidate" not in report["plan"]["targets"]:
            _check(
                "platform" not in report["run"] and "auth_mode" not in report["plan"].get("fingerprint", {})
            )
        if source is None:
            source = meta
            scenarios = {k: {"settings": v["settings"], "counts": {}} for k, v in checks.items()}
        _check(meta == source, "Разные источники, модели, API или маршруты.")
        _check(scenarios.keys() == checks.keys(), "Наборы сценариев различаются.")
        _check(all(run["id"] != prev["id"] for prev in runs), "Один и тот же прогон указан дважды.")
        runs.append(run)
        for name, row in checks.items():
            entry = scenarios[name]
            _check(
                entry["settings"] == row["settings"], "Различаются лимиты, режимы рассуждений или потока."
            )
            counts = entry["counts"]
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            if form := row.get("tool_input_format"):
                formats = entry.setdefault("tool_input_formats", {})
                formats[form] = formats.get(form, 0) + 1
    hint = _hosting(reports, "candidate" if gateway_control else "reference")
    _check(
        hint == "unknown" or (gateway_control and hint == f"{source.get('platform')}_possible"),
        "Проверьте признаки площадки в контроле. Для шлюза с такими признаками нужна согласованная метка --platform.",
    )
    for entry in scenarios.values():
        entry["confirmed"] = entry["counts"].get("PASS", 0) == len(runs)
    return {"format": FORMAT, "contract": version, **source, "runs": runs, "scenarios": scenarios}


def assess(baseline, report, *, max_age_days=30, routes_verified=False):
    """Compare only matched checks. Do not copy arbitrary report or baseline fields."""
    _check(baseline["format"] == FORMAT and baseline["contract"] in READABLE_CONTRACTS)
    _check(type(max_age_days) is int and 1 <= max_age_days <= 3650)
    meta, run, checks = _observation(report, "candidate")
    _check(all(meta[k] == baseline[k] for k in ("model", "api")), "Не совпадают модель или API.")
    source = baseline["source"]
    _check(source in ("official", "gateway"))
    if source == "official":
        _check("route_tag" not in baseline and "route_hash" not in baseline)
        _check(not report["run"].get("same_endpoint"), "Указан тот же официальный API, что и в эталоне.")
    if source == "gateway":
        _check(valid_tag(baseline["route_tag"]) and re.fullmatch(r"[a-f0-9]{64}", baseline["route_hash"]))
        _check(valid_tag(meta.get("route_tag")), "Укажите метку маршрута в проверяемом прогоне.")
        _check(meta["route_tag"] != baseline["route_tag"], "Для сравнения нужны разные маршруты.")
        if meta["route_hash"] == baseline["route_hash"]:
            _check(
                routes_verified is True,
                "Подключения совпадают. Сверьте фактические маршруты до --routes-verified.",
            )
    runs = baseline["runs"]
    ids = {x["id"] for x in runs}
    _check(len(ids) == len(runs) >= MIN_RUNS and all(re.fullmatch(r"[a-f0-9]{32}", x) for x in ids))
    _check(run["id"] not in ids, "Прогон уже использован для эталона.")
    dates = [_date(x["at"]) for x in runs] + [_date(run["at"])]
    stale = datetime.now(timezone.utc) - min(dates) > timedelta(days=max_age_days)
    return _compare(baseline, checks, stale)


def _validate_counts(reference, name, row, size):
    counts = row["counts"]
    _check(isinstance(counts, dict) and counts.keys() <= set(STATES))
    _check(all(type(n) is int and n >= 0 for n in counts.values()) and sum(counts.values()) == size)
    passed = counts.get("PASS", 0)
    _check(row["confirmed"] is (passed == size))
    if (
        reference["contract"] != CONTRACT
        or reference["api"] != "messages"
        or name not in MESSAGES_TOOL_STREAMS
    ):
        _check("tool_input_formats" not in row)
        return
    formats = row.get("tool_input_formats", {})
    if "tool_input_formats" in row:
        _check(isinstance(formats, dict) and formats and formats.keys() <= TOOL_INPUT_FORMAT.keys())
        _check(all(type(n) is int and n > 0 for n in formats.values()))
    _check(sum(formats.values()) <= size - counts.get("SKIPPED", 0))
    _check(formats.get("invalid", 0) <= counts.get("FAIL", 0))
    _check(formats.get("object", 0) + formats.get("missing", 0) >= passed)


def _compare(reference_data, checks, stale):
    """Match one checked observation against one reference using identical settings."""
    rows = []
    known = {s.name for s in extended.profile("extended")}
    reference = reference_data["scenarios"]
    runs = reference_data["runs"]
    _check(reference and reference.keys() <= known)
    for name in sorted(reference.keys() | checks.keys()):
        entry, observed = reference.get(name), checks.get(name)
        if name in reference:
            _validate_counts(reference_data, name, entry, len(runs))
        status = observed["status"] if observed else None
        if stale:
            verdict = "STALE"
        elif not entry or not entry["confirmed"]:
            verdict = "NO_EVIDENCE"
        elif not observed or status == "SKIPPED":
            verdict = "NOT_TESTED"
        elif entry["settings"] != observed["settings"] or (
            observed.get("legacy_stream_failure") and reference_data["contract"] == CONTRACT
        ):
            verdict = "NOT_COMPARABLE"
        elif status == "INCONCLUSIVE":
            verdict = "INCONCLUSIVE"
        else:
            verdict = "MATCH" if status == "PASS" else "DIFF"
        row = {"scenario": name, "status": status, "verdict": verdict}
        if observed and "tool_input_format" in observed:
            row["tool_input_format"] = observed["tool_input_format"]
        if entry and "tool_input_formats" in entry:
            row["reference_tool_input_formats"] = dict(entry["tool_input_formats"])
        rows.append(row)
    return {
        "source": reference_data["source"],
        "model": reference_data["model"],
        "api": reference_data["api"],
        "rows": rows,
        "counts": dict(Counter(r["verdict"] for r in rows)),
    }


def register(sub):
    p = sub.add_parser("baseline", allow_abbrev=False, help="Собрать эталон из отчётов live")
    p.add_argument("--report", nargs="+", required=True, type=Path, help="Не менее трёх JSON-отчётов")
    p.add_argument("--gateway-control", action="store_true", help="Контрольный маршрут вместо прямого API")
    p.add_argument("--out", required=True, type=Path, help="Новый файл эталона JSON")
    p = sub.add_parser("assess", allow_abbrev=False, help="Сопоставить результат шлюза с эталоном")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument(
        "--routes-verified", action="store_true", help="Подтверждаю разные маршруты за одним адресом"
    )
    p.add_argument("--report", type=Path, required=True, help="JSON-отчёт проверяемого шлюза")
    p.add_argument(
        "--max-age-days", type=int, default=30, help="Предельный возраст данных, по умолчанию 30 суток"
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", type=Path)


def _markdown(result):
    name = "прямой API" if result["source"] == "official" else "контрольный маршрут шлюза"
    lines = [
        f"# KYA · {result['model']} · {result['api']}",
        "",
        f"Источник эталона — {name}.",
        "",
        "| Сценарий | Шлюз | Сравнение |",
        "|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(f"| {row['scenario']} | {row['status'] or '—'} | {row['verdict']} |")
        if form := row.get("tool_input_format"):
            lines.append(f"| | {TOOL_INPUT_FORMAT[form]} | |")
        if missing := row.get("reference_tool_input_formats", {}).get("missing"):
            lines.append(f"| | | В эталоне отсутствует `input` в {missing} прогонах |")
    return "\n".join(lines)


def main(args, load):
    try:
        if args.command == "baseline":
            result = build([load(p) for p in args.report], gateway_control=args.gateway_control)
            text = json.dumps(result, indent=2)
        else:
            result = assess(
                load(args.baseline),
                load(args.report),
                max_age_days=args.max_age_days,
                routes_verified=args.routes_verified,
            )
            text = json.dumps(result, indent=2) if args.json else _markdown(result)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)
        if args.command == "baseline":
            confirmed = sum(r["confirmed"] for r in result["scenarios"].values())
            source = "прямой API" if result["source"] == "official" else "контрольный маршрут шлюза"
            print(f"Источник — {source}. Подтверждено {confirmed} из {len(result['scenarios'])} сценариев.")
            return 0 if confirmed else 1
        return 0 if set(result["counts"]) == {"MATCH"} else 1
    except EvidenceError as exc:
        print(str(exc), file=sys.stderr)
    except FileExistsError:
        print("Файл уже есть. Укажите другой путь.", file=sys.stderr)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        RecursionError,
        OverflowError,
    ):
        print("Проверьте форматы отчётов, путь и версию KYA.", file=sys.stderr)
    return 2
