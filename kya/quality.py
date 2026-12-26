"""Versioned exact-answer probes. Never store or echo response text."""

import json
from collections import Counter

from . import contract, core, demo
from .common import parse_json
from .quality_tasks import TASKS, VERSION

CASES = {"quality.json", "quality.sse"}
REFERENCE_RUNS = 3
MIN_STABLE = 6
MIN_DROP = 2


def scenario(name, marks=None, *, format_warnings=None):
    """A wrong answer is graded. A broken response stops the series as an API failure."""

    def check(api, model, send):
        for task in TASKS:
            raw = send(contract.text_request(api, model, task.prompt))
            text = contract.final_text(api, contract.decode(api, raw, tool=False))
            text.encode("utf-8")  # Unpaired JSON surrogates invalidate the reply, not the skill.
            if marks is not None:
                graded = task.grade(text)
                marks[task.id] = graded["ok"]
                if format_warnings is not None and graded["format_warning"]:
                    format_warnings[task.id] = graded["match"]

    return core.Scenario(name, len(TASKS), check, stream=name.endswith(".sse"))


def simulated(request):
    task = TASKS[request.turn - 1]
    result = demo._text(request.target.api, task.answer, request.stream)
    if request.stream:
        return core.Reply(200, "text/event-stream", result["sse"])
    return core.Reply(200, "application/json", json.dumps(result))


def score(marks, *, format_warnings=None):
    correct = sum(marks.values())
    complete = len(marks) == len(TASKS)
    result = {
        "version": VERSION,
        "complete": complete,
        "graded": len(marks),
        "correct": correct,
        "missing": len(TASKS) - len(marks),
        "accuracy_pct": 100 * correct / len(TASKS) if complete else None,
        "tasks": marks,
    }
    if format_warnings:
        result["format_warnings"] = dict(format_warnings)
    return result


def install(db):
    # Optional extension of a v2 journal. Existing targets and statement tables are unchanged.
    db.execute("""CREATE TABLE IF NOT EXISTS quality(
        sample INTEGER PRIMARY KEY REFERENCES samples(id),
        complete INTEGER NOT NULL, payload TEXT NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS quality_reference(
        target TEXT PRIMARY KEY REFERENCES targets(target), payload TEXT NOT NULL
    )""")


def _reference(db, target):
    fixed = db.execute("SELECT payload FROM quality_reference WHERE target=?", (target,)).fetchone()
    if fixed:
        return parse_json(fixed["payload"])
    rows = db.execute(
        """SELECT q.sample,q.payload FROM samples s JOIN quality q ON q.sample=s.id
           WHERE s.target=? AND q.complete=1 ORDER BY s.id DESC LIMIT ?""",
        (target, REFERENCE_RUNS),
    ).fetchall()[::-1]
    results = [parse_json(row["payload"])["tasks"] for row in rows]
    stable = []
    if len(results) == REFERENCE_RUNS:
        stable = sorted(k for k in results[0] if all(run[k] for run in results))
    return {
        "samples": [row["sample"] for row in rows],
        "stable": stable,
        "ready": len(stable) >= MIN_STABLE,
    }


def _compare(reference, result):
    missed = []
    if not result["complete"]:
        signal = "incomplete"
    elif not reference["ready"]:
        signal = "learning" if len(reference["samples"]) < REFERENCE_RUNS else "weak_reference"
    else:
        missed = [k for k in reference["stable"] if not result["tasks"][k]]
        signal = "drop" if len(missed) >= MIN_DROP else "watch" if missed else "clear"
    return {"signal": signal, "missed_stable": missed}


def _transition(previous, prior, current, older=None):
    if current["signal"] == prior["signal"] == "drop":
        if len(set(current["missed_stable"]) & set(prior["missed_stable"])) >= MIN_DROP:
            return "quality_drop", "repeated_tasks"
        if older and older["signal"] == "drop":
            return "quality_drop", "sustained_drop"
    if current["signal"] == prior["signal"] == "clear":
        return "clear", None
    return previous, None


def _active_confirmation(db, target):
    if target["audit_state"] != "quality_drop":
        return None
    row = db.execute(
        """SELECT q.payload FROM samples s JOIN quality q ON q.sample=s.id
           WHERE s.target=? ORDER BY s.id DESC LIMIT 1""",
        (target["target"],),
    ).fetchone()
    # Older journals do not contain the evidence that originally opened the alert.
    return parse_json(row["payload"]).get("confirmation") if row else None


def _assess(db, target, sid, recent, result):
    previous = target["audit_state"]
    confirmation = _active_confirmation(db, target)
    if len(recent) < 2:
        return previous, confirmation
    # The scheduler supplies only the last pair. Keep gaps in the extra lookback
    # and ignore only intervals covered by a still-running probe, like Ledger._recent.
    rows = db.execute(
        """SELECT s.id,q.payload FROM samples s LEFT JOIN quality q ON q.sample=s.id
           WHERE s.target=? AND s.id<=? AND s.reason IS NOT 'overlap' ORDER BY s.id DESC LIMIT 2""",
        (target["target"], recent[-2]["id"]),
    ).fetchall()
    if not rows or not rows[0]["payload"]:
        return previous, confirmation
    prior = parse_json(rows[0]["payload"])
    older = parse_json(rows[1]["payload"]) if len(rows) == 2 and rows[1]["payload"] else None
    state, reason = _transition(previous, prior, result, older)
    if state != "quality_drop":
        return state, None
    if reason and (
        not confirmation or (reason == "repeated_tasks" and confirmation["reason"] == "sustained_drop")
    ):
        window = [(rows[0]["id"], prior), (sid, result)]
        if reason == "sustained_drop":
            window.insert(0, (rows[1]["id"], older))
        confirmation = {
            "reason": reason,
            "samples": [sample for sample, _ in window],
            "missed_stable": [run["missed_stable"] for _, run in window],
        }
    return state, confirmation


def record(db, target, sid, recent, result):
    previous = target["audit_state"]
    if not result:
        return previous
    reference = _reference(db, target["target"])
    result.update(_compare(reference, result))
    state, result["confirmation"] = _assess(db, target, sid, recent, result)
    db.execute("INSERT INTO quality VALUES (?,?,?)", (sid, result["complete"], json.dumps(result)))
    if result["complete"] and not reference["ready"]:
        # Try the latest three completed rounds until a reliable set exists, then freeze it.
        current = _reference(db, target["target"])
        if current["ready"]:
            db.execute(
                "INSERT INTO quality_reference VALUES (?,?)", (target["target"], json.dumps(current))
            )
    return state


def summary(db, target, since, now, tail):
    rows = db.execute(
        """SELECT s.id,s.at,q.payload FROM samples s LEFT JOIN quality q ON q.sample=s.id
           WHERE s.target=? AND s.at BETWEEN ? AND ? AND s.calls>0 ORDER BY s.id""",
        (target["target"], since, now),
    ).fetchall()
    runs = [dict(parse_json(r["payload"]), sample=r["id"], at=r["at"]) for r in rows if r["payload"]]
    complete = [r for r in runs if r["complete"]]
    correct = sum(r["correct"] for r in complete)
    graded = sum(r["graded"] for r in complete)
    result = {
        "state": target["audit_state"],
        "confirmation": _active_confirmation(db, target),
        "reference": _reference(db, target["target"]),
        "complete_runs": len(complete),
        "partial_runs": len(runs) - len(complete),
        "unconfirmed_runs": len(rows) - len(runs),
        "correct": correct,
        "graded": graded,
        "accuracy_pct": 100 * correct / graded if graded else None,
        "errors_by_task": dict(Counter(k for r in complete for k, ok in r["tasks"].items() if not ok)),
        "signals": dict(Counter(r["signal"] for r in runs)),
        "latest": runs[-1] if runs else None,
    }
    if tail:
        result["recent"] = runs[-tail:]
    return result
