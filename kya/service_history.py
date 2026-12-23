"""Per-route benchmark trend derived from completed service jobs, never from raw samples."""

from . import quality
from .common import parse_json


def _score(result):
    step = next((s for s in result["steps"] if s["kind"] == "quality"), {})
    score = step.get("score")
    if not score or score.get("version") != quality.VERSION:
        return quality.score({})
    return score


def trend(db, job, result, *, binding=None, eligible=True):
    if job["kind"] == "daily":
        return None
    score = _score(result) if eligible else quality.score({})
    # Bind the frozen set to one route, model, provider, API and version of the challenge set.
    query = """SELECT id,started,scheduled,revision,status,result,trend FROM service_jobs
               WHERE target=? AND provider=? AND model=? AND api=? AND kind!='daily' AND id!=?"""
    params = tuple(job[k] for k in ("target", "provider", "model", "api", "id"))
    history = db.execute(
        query + " AND trend IS NOT NULL ORDER BY started DESC,scheduled DESC,id DESC LIMIT 1", params
    ).fetchone()
    last = parse_json(history["trend"]) if history else {}
    if last.get("version") != quality.VERSION or last.get("_binding") != binding:
        last = {}
    ids = list(last.get("reference_jobs", []))
    calibrating = len(last.get("stable", [])) < quality.MIN_STABLE
    if calibrating and score["complete"]:
        ids.append(job["id"])
        ids = ids[-quality.REFERENCE_RUNS :]
    stable = []
    if len(ids) == quality.REFERENCE_RUNS:
        if calibrating and score["complete"]:
            marks = [score["tasks"]]
            for sample_id in ids[:-1]:
                sample = db.execute("SELECT result FROM service_jobs WHERE id=?", (sample_id,)).fetchone()
                marks.append(_score(parse_json(sample["result"]))["tasks"])
            stable = sorted(t.id for t in quality.TASKS if all(m.get(t.id) for m in marks))
        else:
            stable = last["stable"]
    ref = {"samples": ids, "stable": stable, "ready": len(stable) >= quality.MIN_STABLE}
    current = quality._compare(ref, score)
    state = last.get("state", "clear")
    confirmation = None
    if not calibrating:
        previous = []
        cursor = job["scheduled"]
        phase = parse_json(job["event"]).get("weekly_slot", cursor)
        for row in db.execute(
            query + " AND status NOT IN ('QUEUED','RUNNING') ORDER BY scheduled DESC,id DESC LIMIT 2",
            params,
        ):
            # Manual runs either side of a missed weekly slot cannot confirm one another.
            next_weekly = row["scheduled"] + 1 + (phase - row["scheduled"] - 1) % (7 * 86400)
            if (
                not row["trend"]
                or next_weekly < cursor
                or row["started"] < job["started"] - 15 * 86400
                or row["revision"] != job["revision"]
                or not 0 <= cursor - row["scheduled"] <= 7 * 86400
            ):
                break
            cursor = row["scheduled"]
            past = parse_json(row["trend"])
            if (
                past.get("_binding") != binding
                or past["reference_jobs"] != ids
                or row["id"] in ids
                or past["signal"] == "incomplete"
            ):
                break
            previous.append(quality._compare(ref, _score(parse_json(row["result"]))))
        if previous:
            state, confirmation = quality._transition(
                state, previous[0], current, previous[1] if len(previous) > 1 else None
            )
    signal = current["signal"]
    if calibrating and ref["ready"] and score["complete"]:
        signal = "learning"
        current["missed_stable"] = []
    status = {"clear": "STABLE", "drop": "WATCH"}.get(signal, signal.upper())
    if state == "quality_drop":
        status = "DROP"
    return {
        "_binding": binding,
        "confirmation": confirmation,
        "version": quality.VERSION,
        "status": status,
        "state": state,
        "signal": signal,
        "reference_jobs": ids,
        "stable": stable,
        "correct": score["correct"],
        "graded": score["graded"],
        "missed_stable": current["missed_stable"],
    }
