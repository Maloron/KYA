"""Use a preloaded Dubias detector or import existing scores."""

from .common import label
from .core import active_targets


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
        if "statuses" in score and (
            score["statuses"] != [200, 200, 200] or any(type(v) is not int for v in score["statuses"])
        ):
            raise ValueError("Incomplete HTTP evidence")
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


def _validate_live(doc, scores, skipped):
    plan = doc["plan"]
    fp = plan["fingerprint"]
    targets = plan.get("targets")
    if targets not in (["reference"], ["candidate"], ["reference", "candidate"]):
        raise ValueError("Invalid targets")
    targets = active_targets(plan)
    route = doc.get("run", {}).get("route_tag", "candidate")
    expected = {label(route) if name == "candidate" else name for name in targets}
    if len(expected) != len(targets) or ("candidate" in targets and route == "reference"):
        raise ValueError("Ambiguous route tags")
    if not fp["available"]:
        return expected
    actual = [s.get("tag") for s in scores] + skipped
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing or duplicate series")
    for score in scores:
        codes = score.get("statuses")
        if (
            score.get("model") != fp.get("model")
            or not isinstance(codes, list)
            or not 1 <= len(codes) <= 3
            or any(v is not None and (type(v) is not int or not 100 <= v <= 599) for v in codes)
            or (score["decision"] != "partial" and codes != [200, 200, 200])
            or (score["decision"] == "partial" and codes[-1] != score.get("http"))
        ):
            raise ValueError("Inconsistent live series")
    return expected


def summarize(doc: dict, controls: tuple[str, ...] = ()) -> dict:
    """Top1 is the raw agreement count, even when direct controls disagree.

    Confidence refers to the first candidate in the reference bank. Unscored
    series never count as a mismatch, even if a partial ranking is available.
    """
    if not isinstance(doc, dict):
        raise TypeError("Invalid Dubias report")
    scores = doc.get("scores", [])
    skipped = []
    missing = False
    plan = doc.get("plan")
    if doc.get("sent") is True and isinstance(plan, dict) and isinstance(plan.get("fingerprint"), dict):
        skipped = doc.get("fingerprint_skipped", [])
        if not isinstance(skipped, list):
            raise ValueError("Invalid skipped series")
        skipped = [label(tag) for tag in skipped]
        missing = plan["fingerprint"].get("available") is False
        if len(set(skipped)) != len(skipped) or (missing and (scores or skipped)):
            raise ValueError("Inconsistent skipped series")
    if not isinstance(scores, list) or not (scores or skipped or missing):
        raise ValueError("Expected a nonempty Dubias scores list")
    if not isinstance(controls, tuple):
        raise TypeError("Expected a tuple of control tags")
    tags = {label(tag) for tag in controls}
    rows = [_row(score) for score in scores]
    sources = {row["tag"] for row in rows}
    if doc.get("sent") is True and isinstance(plan, dict) and isinstance(plan.get("fingerprint"), dict):
        sources = _validate_live(doc, scores, skipped)
    if tags - sources:
        raise ValueError("Unknown control")
    if set(skipped).intersection(row["tag"] for row in rows):
        raise ValueError("Conflicting series")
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
        "skipped": skipped,
        "no_reference": missing,
        "scored": scored,
        "top1": sum(row["rank"] == 1 for row in rows),
        "invalid": len(rows) - scored,
        "ambiguous": sum(row["discordant_controls"] for row in rows),
        "rows": rows,
    }
