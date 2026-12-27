"""One opt-in fingerprint series, independent of API compatibility verdicts."""

from .common import label
from .fingerprint import Detector, DetectorError

SAMPLES = 3
DEFAULT_DUBIAS_MAX_TOKENS = 6144


def prepare(args, targets, budget):
    """Include the optional series in the same limit as the API checks."""
    detector = Detector(args.dubias_root)
    available = detector.supports(args.model)
    extra = SAMPLES * len(targets) if available else 0
    budget["fingerprint"] = {
        "available": available,
        "bank": detector.built_at,
        "bank_sha256": detector.bank_sha256,
        "max_calls": extra,
        "max_tokens": args.max_tokens,
    }
    budget["max_calls"] += extra
    if available:
        budget["fingerprint"]["model"] = detector.bank_model(args.model)
    return detector


def run(data, detector, prompts, targets, sessions):
    from . import fingerprint_api

    ask_fn = fingerprint_api.ask
    data["scores"] = []
    data["fingerprint_skipped"] = []
    for target in targets:
        client = sessions[target.name]
        tag = data["run"].get("route_tag", target.name) if target.name == "candidate" else target.name
        if client.stopped or getattr(client, "transient_streak", 0) > 0:
            data["fingerprint_skipped"].append(tag)
            continue

        def _ask(prompt, t=target, c=client):
            diag = {}
            if ask_fn is fingerprint_api._DEFAULT_ASK:
                status, text = ask_fn(t, c.endpoint, c.key, prompt, c.cap, diagnostic=diag)
            else:
                status, text = ask_fn(t, c.endpoint, c.key, prompt, c.cap)
            return status, text, diag.get("unscored_reason")

        row = series(
            detector,
            prompts,
            model=target.model,
            tag=tag,
            ask=_ask,
        )
        data["calls"] += len(row["statuses"])
        data["scores"].append(row)


def series(detector, challenges, *, model, tag, ask):
    """Call the supplied transport at most three times. Discard sample text after scoring."""
    claimed = detector.bank_model(model)
    tag = label(tag)
    if len(challenges) != SAMPLES or any(not isinstance(p, str) or not p.strip() for p in challenges):
        raise DetectorError("Нужны три задания Dubias.")
    samples, statuses = [], []
    for prompt in challenges:
        reply = ask(prompt)
        if len(reply) == 3:
            status, text, unscored_reason = reply
        else:
            status, text = reply
            unscored_reason = None
        statuses.append(status or None)
        if status != 200 or not text:
            reason = unscored_reason or ("http_error" if status != 200 else "empty_visible_text")
            return {
                "model": claimed,
                "tag": tag,
                "decision": "partial",
                "used": 0,
                "http": status or None,
                "statuses": statuses,
                "unscored_reason": reason,
            }
        samples.append(text)
    try:
        row = detector.analyze(samples, tag=tag, model=model)
    except DetectorError:
        # Preserve the API checks and the count of requests already charged.
        return {
            "model": claimed,
            "tag": tag,
            "decision": "unscorable",
            "used": 0,
            "reason": "detector_error",
            "unscored_reason": "detector_error",
            "statuses": statuses,
        }
    exported = {k: row[k] for k in ("model", "tag", "decision", "used")}
    exported["statuses"] = statuses
    if row["decision"] == "scored":
        exported.update(
            top3=[{"model": row["top"]}],
            rank=row["rank"],
            confidence=row["confidence"],
            confidenceScope="reference-closed-set" if row["confidence"] is not None else None,
        )
    else:
        exported["unscored_reason"] = row["decision"]
    return exported


def describe(data):
    plan = data["plan"]["fingerprint"]
    lines = ["", "## Dubias · сходство с моделями в банке", "", f"Версия банка · {plan['bank']}"]
    if not plan["available"]:
        return lines + ["В банке нет точного ID. Запросов к модели для Dubias не было."]
    lines.append(f"До {plan['max_calls']} вызовов, лимит ответа {plan['max_tokens']} токенов на вызов.")
    for row in data.get("scores", ()):
        prefix = f"- {row['tag']} · "
        if row["decision"] != "scored":
            detail = row.get("unscored_reason")
            suffix = f", причина {detail}" if detail else ""
            hint = ""
            if detail in ("truncated_max_tokens", "empty_visible_text"):
                hint = " · попробуйте увеличить --max-tokens"
            lines.append(
                prefix + f"без оценки ({row['decision']}{suffix}, запросов {len(row['statuses'])}){hint}"
            )
            continue
        lines.append(
            prefix + f"заявлена {row['model']}, место {row['rank']}, лидер {row['top3'][0]['model']}"
        )
    if data.get("fingerprint_skipped"):
        lines.append("Серия пропущена после остановки запросов к " + ", ".join(data["fingerprint_skipped"]))
    lines.append("Первое место показывает сходство в этом банке. Оно не доказывает подлинность модели.")
    return lines
