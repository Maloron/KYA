"""Compare independent, tagged Dubias observations without running the SDK or a model."""

import re
from collections import Counter
from datetime import datetime, timezone

from . import baseline, contract, dubias, hosting
from .common import label
from .core import active_targets
from .evidence import validate_plan
from .fingerprint import _ALIASES
from .model_import import GOOGLE_REDIRECTS

MIN_RUNS = 3


def possible_redirect(model, leader, platform=None):
    """Keep both raw IDs. An unknown route may use the Developer API, but Vertex is distinct."""
    if platform in (None, "google"):
        for old, new in GOOGLE_REDIRECTS.items():
            if (model == old and leader in (old, new)) or (model == new and leader == old):
                return {"from": old, "to": new}
    return None


def _redirect_note(redirect):
    return (
        f"В Gemini Developer API Google перенаправляет {redirect['from']} на {redirect['to']}. "
        "По этому отпечатку нельзя подтвердить точную версию или подмену. Уточните площадку."
    )


def _require(condition):
    if not condition:
        raise ValueError


def _model(value):
    # Allow provider/model and version suffixes, but never export paths as model IDs.
    _require(re.fullmatch(r"(?:[a-zA-Z0-9][a-zA-Z0-9._-]*/)?[a-zA-Z0-9][a-zA-Z0-9._:-]*", label(value)))
    return value


def _observation(doc, *, side="candidate"):
    """Validate a complete live report, including both sides of paired measurements."""
    run, plan = doc["run"], doc["plan"]
    fp = plan["fingerprint"]
    tag = run.get("route_tag", "candidate")
    _require(
        doc["sent"] is True
        and run["format"] == baseline.LIVE
        and run["contract"] in baseline.READABLE_CONTRACTS
    )
    _require(re.fullmatch("[0-9a-f]{32}", run["id"]))
    if side == "candidate":
        _require("route_tag" in run and "same_endpoint" not in run)
    if "route_tag" in run or "route_hash" in run:
        _require("candidate" in plan["targets"] and "route_tag" in run)
        _require(baseline.valid_tag(tag) and tag != "reference")
        _require(re.fullmatch("[0-9a-f]{64}", run["route_hash"]))
    at = datetime.fromisoformat(run["at"].replace("Z", "+00:00"))
    _require(at.tzinfo is not None and at <= datetime.now(timezone.utc))
    model = _model(doc["model"])
    _require(doc["api"] in contract.APIS and type(fp["available"]) is bool)
    if fp["available"]:
        _require(_model(fp["model"]) in (model, _ALIASES.get(model)))
    else:
        # Without a bank entry, live can only have sent the ordinary API scenarios.
        _require(plan["scenarios"] and "model" not in fp and "scores" not in doc)
        _require("fingerprint_skipped" not in doc)
    _require(type(fp["max_tokens"]) is int and 1 <= fp["max_tokens"] <= 8192)
    _require(re.fullmatch(r"[0-9T:.+Z -]{10,40}", fp["bank"]))
    bank = datetime.fromisoformat(fp["bank"].replace("Z", "+00:00"))
    _require(bank.tzinfo is not None and bank <= at)
    if "bank_sha256" in fp:
        _require(re.fullmatch("[0-9a-f]{64}", fp["bank_sha256"]))
    if "auth_mode" in fp:
        _require(fp["auth_mode"] in ("bearer", "native"))
        _require(fp["auth_mode"] == "bearer" or doc["api"] in ("messages", "gemini"))

    # Validate all series, including a direct control that may contradict the bank.
    result = dubias.summarize(doc)
    active = active_targets(plan)
    _require(side in active)
    expected_calls = 3 * len(active) if fp["available"] else 0
    _require(type(fp["max_calls"]) is int and fp["max_calls"] == expected_calls)
    _require(type(plan["max_calls"]) is int and type(doc["calls"]) is int)
    for score in doc.get("scores", []):
        codes = score["statuses"]
        _require(all(code == 200 for code in codes[:-1]))
        if score["decision"] == "scored":
            _require(score.get("http") is None and len(score["top3"]) == 1)
            _model(score["top3"][0]["model"])
        else:
            _require("rank" not in score and "top3" not in score)
            if score["decision"] == "partial":
                _require(score["used"] == 0)
            else:
                _require(score.get("http") is None)
    if plan["scenarios"]:
        validate_plan(doc)
    else:
        _require(plan["scenarios"] == {} and doc["rows"] == [] and doc["limits"] == {})
        _require("by_target" not in plan and "catalog" not in plan)
        _require(doc["reference"] is None or (doc["reference"] == "reference" and "reference" in active))
        _require(not result["skipped"] and plan["max_calls"] == fp["max_calls"])
        _require(doc["calls"] == sum(len(s["statuses"]) for s in doc["scores"]))

    meta = {
        "model": model,
        "api": doc["api"],
        "route_tag": tag,
        "bank": bank.isoformat(),
        "bank_binding": "sha256" if "bank_sha256" in fp else "built_at",
        "bank_model": fp.get("model"),
        "auth_mode": fp.get("auth_mode", "unknown"),
        "max_tokens": fp["max_tokens"],
    }
    if side == "reference":
        meta["route_tag"] = "reference"
        meta["auth_mode"] = "bearer" if doc["api"] in ("chat", "responses") else "native"
    elif "platform" in run:
        _require(run["platform"] in hosting.PLATFORMS)
        meta["platform"] = run["platform"]
    binding = (meta, run.get("route_hash") if side == "candidate" else None, fp.get("bank_sha256"))
    leaders = {row["tag"]: row["top"] for row in result["rows"]}
    signals = {}
    if "hosting" in doc:
        _require(isinstance(doc["hosting"], dict) and set(doc["hosting"]) == set(active))
        for target, item in doc["hosting"].items():
            _require(isinstance(item, dict) and set(item) == {"api", "fingerprint"})
            ok = sum(r["http"].count(200) for r in doc["rows"] if r["target"] == target)
            hosting.checked_signals(item["api"], ok)
            name = tag if target == "candidate" else target
            ok = sum(r["statuses"].count(200) for r in doc.get("scores", []) if r["tag"] == name)
            markers = hosting.checked_signals(item["fingerprint"], ok)
            if leaders.get(name) and (leaders.get(tag) if side == "candidate" else target == "reference"):
                signals[target] = markers
    paired = side == "candidate" and "reference" in active
    return binding, run["id"], at.astimezone(timezone.utc), leaders, paired, signals


def _window(reports, ids, binding=None, *, target="candidate"):
    if not isinstance(reports, (list, tuple)) or not reports:
        raise ValueError("Нужен хотя бы один JSON-отчёт live с Dubias и меткой маршрута.")
    dates = set()
    alternatives = Counter()
    top1 = skipped = unscored = controls = control_top1 = control_missing = 0
    paired = paired_top1 = no_reference = 0
    missing_pair = False
    observed = {"candidate": set(), "reference": set()}
    for doc in reports:
        try:
            current, run_id, at, leaders, planned, signals = _observation(doc, side=target)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError):
            raise ValueError(
                "Проверьте отчёт live, метку маршрута, версию банка и результаты Dubias."
            ) from None
        if binding is not None and binding != current:
            raise ValueError(
                "Различаются маршрут, площадка, способ авторизации, модель, API, банк или лимит ответа."
            )
        if run_id in ids or at in dates:
            raise ValueError("Для сравнения нужны разные ID и время прогонов.")
        ids.add(run_id)
        dates.add(at)
        binding = current
        for side, markers in signals.items():
            observed[side].update(markers)
        meta = binding[0]
        tag, expected = meta["route_tag"], meta["bank_model"]
        if expected is None:
            no_reference += 1
            continue
        if planned:
            control = leaders.get("reference")
            controls += control is not None
            control_top1 += control == expected
            control_missing += control is None
            if leaders.get(tag) is not None:
                missing_pair |= control is None
                paired += control is not None
                paired_top1 += control == expected
        if tag not in leaders:
            skipped += 1
        elif leaders[tag] is None:
            unscored += 1
        elif leaders[tag] == expected:
            top1 += 1
        else:
            alternatives[leaders[tag]] += 1

    scored = top1 + sum(alternatives.values())
    # Two spellings of the same release cannot identify a different model.
    same_release = any(
        _ALIASES.get(name, name) == _ALIASES.get(expected, expected) for name in alternatives
    )
    environments = {side: hosting.summarize(values) for side, values in observed.items()}
    platform = meta.get("platform")
    redirect = None
    if scored and len(alternatives) <= 1:
        redirect = possible_redirect(expected, next(iter(alternatives), expected), platform)
    candidate = environments["candidate"]
    conflict = environments["reference"] != "unknown" or candidate == "conflicting"
    if platform and candidate not in ("unknown", f"{platform}_possible"):
        conflict = True
    cross_platform = candidate != "unknown" or (platform and platform != hosting.NATIVE[meta["api"]])
    # A cloud intermediary and the native control need not behave identically.
    # Keep the actual ranking, but don't escalate the difference across environments.
    if no_reference:
        verdict = "NO_REFERENCE"
    elif (
        conflict
        or (alternatives and cross_platform)
        or control_top1 != controls
        or len(alternatives) > 1
        or (top1 and alternatives)
        or same_release
        or redirect
    ):
        verdict = "AMBIGUOUS"
    elif missing_pair:
        verdict = "INSUFFICIENT"
    elif alternatives and scored == 1:
        verdict = "SINGLE_SIGNAL"
    elif scored < MIN_RUNS:
        verdict = "INSUFFICIENT"
    else:
        verdict = "REPEATED_SIGNAL" if alternatives else "CONSISTENT"
    summary = {
        "format": "kya.identity/1",
        **meta,
        "first_at": min(dates).isoformat(),
        "last_at": max(dates).isoformat(),
        "runs": len(reports),
        "scored": scored,
        "top1": top1,
        "alternatives": dict(sorted(alternatives.items())),
        "unscored": unscored,
        "skipped": skipped,
        "no_reference": no_reference,
        "controls": controls,
        "control_top1": control_top1,
        "control_missing": control_missing,
        "control_not_planned": len(reports) - controls - control_missing,
        "paired": paired,
        "paired_top1": paired_top1,
        "hosting": environments,
        "check_platform": bool(conflict or (alternatives and cross_platform)),
        "verdict": verdict,
    }
    if redirect:
        summary["possible_redirect"] = redirect
    return summary, binding


def _change(before, current):
    """Only complete pairs from the same runs can support a change of leader."""
    if before["hosting"] != current["hosting"]:
        return "AMBIGUOUS"
    for window in (before, current):
        if window["verdict"] == "AMBIGUOUS":
            return "AMBIGUOUS"
    for window in (before, current):
        if (
            window["bank_binding"] != "sha256"
            or window["auth_mode"] == "unknown"
            or window["runs"] < MIN_RUNS
            or window["paired_top1"] != window["runs"]
        ):
            return "INSUFFICIENT"
    if before["alternatives"] and current["alternatives"]:
        if before["alternatives"].keys() != current["alternatives"].keys():
            return "AMBIGUOUS"
        return "PERSISTENT_SIGNAL"
    if current["alternatives"]:
        return "NEW_SIGNAL"
    return "RECOVERY" if before["alternatives"] else "STABLE"


def summarize(reports, *, before=None):
    """Compare one route. The optional earlier window must precede every current run."""
    ids = set()
    current, binding = _window(reports, ids)
    if before is not None:
        history, _ = _window(before, ids, binding)
        if datetime.fromisoformat(history["last_at"]) >= datetime.fromisoformat(current["first_at"]):
            raise ValueError("Все прогоны --before должны быть раньше каждого прогона --report.")
        current.update(before=history, change=_change(history, current))
    return current


def _describe_window(summary, title):
    explanations = {
        "NO_REFERENCE": "В банке нет эталона этой модели. Запросов для Dubias не было.",
        "INSUFFICIENT": "Для вывода недостаточно сопоставимых оценок.",
        "SINGLE_SIGNAL": "Единичное расхождение. Повторите на том же маршруте.",
        "AMBIGUOUS": "Сигналы противоречат друг другу. Проверьте контроль и версию модели.",
        "CONSISTENT": "Во всех оценённых сериях лидирует заявленная модель.",
        "REPEATED_SIGNAL": "Устойчивое расхождение. Проверьте модель на прямом контроле.",
    }
    verdict = summary["verdict"]
    if summary["check_platform"]:
        explanations["AMBIGUOUS"] = (
            "Проверьте площадку и повторите на той же версии модели в той же среде. "
            "Рейтинг Dubias сохранён."
        )
    if redirect := summary.get("possible_redirect"):
        explanations["AMBIGUOUS"] = _redirect_note(redirect)
    lines = [
        f"### {title} · {summary['first_at']} — {summary['last_at']}",
        f"**{verdict}** · {explanations[verdict]}",
    ]
    if platform := summary.get("platform"):
        lines.append(f"Ожидаемая площадка по настройкам оператора · {platform}.")
    for side, hint in summary["hosting"].items():
        if hint != "unknown":
            lines.append(
                f"Среда · {side} · {hosting.LABELS[hint]}. Сверьте результат с той же версией "
                "в той же среде. Признаки ответа не подтверждают маршрут."
            )
    if verdict == "NO_REFERENCE":
        return lines + [f"Отчётов без эталона {summary['no_reference']}."]
    lines += [
        f"Оценено серий {summary['scored']}/{summary['runs']}, заявленная модель первая в {summary['top1']}.",
        f"Без оценки {summary['unscored']}, пропущено {summary['skipped']}.",
        (
            f"Парный контроль есть у {summary['paired']}/{summary['scored']} оценённых серий. "
            f"Заявленная модель первая в контроле у {summary['paired_top1']} пар."
        ),
        (
            f"Все прямые контроли · совпало {summary['control_top1']}/{summary['controls']}, "
            f"без оценки {summary['control_missing']}, не планировалось {summary['control_not_planned']}."
        ),
    ]
    lines.extend(f"- {model} на первом месте · {n}" for model, n in summary["alternatives"].items())
    return lines


def describe(summary):
    lines = [f"## Dubias · {summary['route_tag']} · {summary['api']} · {summary['model']}"]
    if "before" in summary:
        explanations = {
            "NEW_SIGNAL": "Раньше лидировала заявленная модель. Теперь лидирует другая.",
            "RECOVERY": "Заявленная модель вернулась на первое место.",
            "PERSISTENT_SIGNAL": "В обоих периодах лидирует одна и та же альтернативная модель.",
            "STABLE": "В обоих периодах лидирует заявленная модель.",
            "AMBIGUOUS": "Лидеры или контрольные результаты противоречат друг другу.",
            "INSUFFICIENT": "Для вывода об изменении недостаточно сопоставимых пар или данных о настройках.",
        }
        change = summary["change"]
        lines.append(f"**{change}** · {explanations[change]}")
        lines.extend(_describe_window(summary["before"], "Ранее"))
    lines.extend(_describe_window(summary, "Текущий период"))
    if summary["bank_binding"] != "sha256":
        lines.append("Старые отчёты позволяют сравнить банки только по дате сборки.")
    if summary["auth_mode"] == "unknown":
        lines.append("В отчётах отсутствует способ авторизации. Сверьте его отдельно.")
    lines.append("Сходство с образцами из банка само по себе не доказывает подмену модели.")
    return "\n\n".join(lines)
