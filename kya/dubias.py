"""Use a preloaded Dubias detector or import existing scores."""

from .common import label


def analyze(detector, outputs, *, tag: str, model: str) -> dict:
    """Analyze three synthetic samples in memory with a local lmfpd detector."""
    tag, model = label(tag), label(model)
    if len(outputs) != 3:
        raise ValueError("Expected three outputs")
    result = detector.analyze(outputs, strict=True)
    score = {"tag": tag, "model": model, "decision": result["decision"], "used": result["used_outputs"]}
    if result["decision"] == "scored":
        ranked = result["results"]
        rank = next((i for i, row in enumerate(ranked, 1) if row["model"] == model), None)
        if rank is None:
            raise ValueError("No matching reference in the bank")
        score.update(
            rank=rank,
            top3=ranked[:3],
            confidence=result["probability"],
            confidenceScope=result["probability_scope"],
        )
    return _row(score)


def _row(score: dict) -> dict:
    if not isinstance(score, dict) or not score:
        raise ValueError("Invalid Dubias series")
    decision = score.get("decision")
    if decision not in ("scored", "invalid_call", "partial", "unscorable", "not_model"):
        raise ValueError("Unknown Dubias decision")
    model = label(score.get("model"))
    tag = label(score.get("tag"))
    http = score.get("http")
    if http is not None and (type(http) is not int or not 100 <= http <= 599):
        raise ValueError("Invalid Dubias HTTP status")
    used = score.get("used", 0)
    if type(used) is not int or not 0 <= used <= 3:
        raise ValueError("Invalid Dubias sample count")
    rank = top = confidence = None
    if decision == "scored":
        rank = score.get("rank")
        candidates = score.get("top3")
        if used != 3 or type(rank) is not int or rank < 1:
            raise ValueError("Incomplete Dubias ranking")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
            raise ValueError("Invalid Dubias candidates")
        names = [label(c.get("model") if isinstance(c, dict) else None) for c in candidates]
        if len(set(names)) != len(names) or any(
            (name == model) != (index == rank) for index, name in enumerate(names, 1)
        ):
            raise ValueError("Inconsistent Dubias ranking")
        top = names[0]
        confidence = score.get("confidence")
        if confidence is not None and (
            type(confidence) not in (float, int)
            or not 0 <= confidence <= 1
            or score.get("confidenceScope") != "reference-closed-set"
        ):
            raise ValueError("Invalid Dubias reference confidence")
    return {
        "tag": tag,
        "model": model,
        "decision": decision,
        "http": http,
        "rank": rank,
        "top": top,
        "confidence": confidence,
        "used": used,
    }


def summarize(doc: dict, controls: tuple[str, ...] = ()) -> dict:
    """Top1 is the raw agreement count, even when direct controls disagree.

    Confidence refers to the first candidate in the reference bank. Unscored
    series never count as a mismatch, even if a partial ranking is available.
    """
    scores = doc.get("scores") if isinstance(doc, dict) else None
    if not isinstance(scores, list) or not scores:
        raise ValueError("Expected a nonempty Dubias scores list")
    if not isinstance(controls, tuple):
        raise TypeError("Expected a tuple of control tags")
    tags = {label(tag) for tag in controls}
    rows = [_row(score) for score in scores]
    if tags - {row["tag"] for row in rows}:
        raise ValueError("Unknown control")
    if len({(row["tag"], row["model"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate Dubias series")
    predictions: dict[str, set[str]] = {}
    for row in rows:
        if row["tag"] in tags and row["top"] is not None:
            predictions.setdefault(row["model"], set()).add(row["top"])
    for row in rows:
        row["discordant_controls"] = row["top"] is not None and len(predictions.get(row["model"], ())) > 1
    scored = sum(row["decision"] == "scored" for row in rows)
    return {
        "series": len(rows),
        "scored": scored,
        "top1": sum(row["rank"] == 1 for row in rows),
        "invalid": len(rows) - scored,
        "ambiguous": sum(row["discordant_controls"] for row in rows),
        "rows": rows,
    }
