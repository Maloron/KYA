"""Recheck recent benchmark results in one read-only monitor snapshot."""

import hashlib
import sqlite3
import time
from contextlib import closing
from itertools import pairwise
from pathlib import Path

from . import baseline, monitor_config, monitor_stats, quality
from .common import parse_json
from .monitor_config import check, integer
from .monitor_store import Ledger, connect

_TASKS = tuple(t.id for t in quality.TASKS)


def _score(db, row, now):
    """Rebuild the score from closed-set marks. Never forward a stored verdict or free text."""
    integer(row["at"], 0, now)
    integer(row["calls"], 0, len(_TASKS))
    data = db.execute("SELECT complete,payload FROM quality WHERE sample=?", (row["id"],)).fetchone()
    if data is None:
        check(row["outcome"] in {None, "missed", "budget", "config", "unknown"})
        return quality.score({})
    item = parse_json(data["payload"])
    marks = item["tasks"]
    check(isinstance(marks, dict) and marks.keys() == set(_TASKS[: len(marks)]))
    check(all(type(mark) is bool for mark in marks.values()))
    result = quality.score(marks)
    check(all(type(item[k]) is type(v) and item[k] == v for k, v in result.items()))
    check(data["complete"] == int(result["complete"]))
    check(row["outcome"] in monitor_stats._OUTCOMES and (row["outcome"] == "ok") == result["complete"])
    check(result["graded"] <= row["calls"] <= result["graded"] + 1)
    if result["complete"]:
        check(row["http"] == 200)
    return result


def _reference(db, name, now):
    ref = quality._reference(db, name)
    ids = ref["samples"]
    check(isinstance(ids, list) and len(ids) <= quality.REFERENCE_RUNS)
    check(all(type(i) is int and i > 0 for i in ids) and sorted(set(ids)) == ids)
    frozen = db.execute("SELECT 1 FROM quality_reference WHERE target=?", (name,)).fetchone()
    check(ref["ready"] is bool(frozen))
    rows = db.execute(
        """SELECT s.* FROM samples s JOIN quality q ON q.sample=s.id
           WHERE s.target=? AND s.id<=? AND q.complete=1 ORDER BY s.id DESC LIMIT ?""",
        (name, ids[-1] if ids else 0, quality.REFERENCE_RUNS),
    ).fetchall()[::-1]
    check([row["id"] for row in rows] == ids)
    check(all(a["at"] < b["at"] for a, b in pairwise(rows)))
    scores = []
    for row in rows:
        score = _score(db, row, now)
        check(score["complete"])
        scores.append(score["tasks"])
    stable = []
    if len(scores) == quality.REFERENCE_RUNS:
        stable = sorted(k for k in _TASKS if all(marks[k] for marks in scores))
    check(ref["stable"] == stable and ref["ready"] is (len(stable) >= quality.MIN_STABLE))
    return ref


def _inspect(db, p, simulate, now, cutoff):
    meta = db.execute("SELECT mode,version FROM kya_monitor LIMIT 2").fetchall()
    check(len(meta) == 1 and tuple(meta[0]) == ("simulate" if simulate else "send", 2))
    ledger = Ledger(db)
    target = ledger._target(p.name)
    check(target is not None and target["signature"] == p.signature)
    check(target["model"] == p.target.model and target["api"] == p.target.api)
    check(target["scenario"] == p.case.name and target["interval"] == p.interval)
    env = hashlib.sha256(p.endpoint.env.encode()).hexdigest()
    origin = hashlib.sha256(f"{p.endpoint.host}:{p.endpoint.port or 443}".encode()).hexdigest()
    binding = db.execute("SELECT origin FROM bindings WHERE env=?", (env,)).fetchone()
    check(binding is not None and binding[0] == origin)
    ref = _reference(db, p.name, now)
    result = {
        "target": p.name,
        "model": p.target.model,
        "api": p.target.api,
        "version": quality.VERSION,
        "case": p.case.name,
        "at": None,
        "status": "NO_DATA",
        "correct": 0,
        "graded": 0,
        "stable": len(ref["stable"]),
        "missed_stable": [],
        "_route_hash": baseline.stamp(p.name, p.endpoint)["route_hash"],
        "_auth_mode": "bearer" if p.endpoint.bearer else "native",
    }
    recent = ledger._recent(p.name, 2**63 - 1, 3)
    if not recent:
        check(not ref["samples"])
        return result
    check(all(a["at"] < b["at"] for a, b in pairwise(recent)))
    row = recent[-1]
    score = _score(db, row, now)
    result.update(at=row["at"], correct=score["correct"], graded=score["graded"])
    if row["at"] < cutoff:
        return dict(result, status="STALE")
    if not score["complete"]:
        return dict(result, status="INCOMPLETE")
    if not ref["ready"]:
        return dict(
            result, status="WEAK_REFERENCE" if len(ref["samples"]) == quality.REFERENCE_RUNS else "LEARNING"
        )
    # Do not let a frozen baseline confirm itself or an old alert confirm a new isolated miss.
    if row["id"] <= ref["samples"][-1]:
        return dict(result, status="LEARNING")
    prior = [
        quality._compare(ref, _score(db, prev, now))
        for prev in recent[:-1]
        if prev["at"] >= cutoff and prev["id"] > ref["samples"][-1]
    ]
    current = quality._compare(ref, score)
    result["missed_stable"] = current["missed_stable"]
    state = target["audit_state"]
    check(state in ("unknown", "clear", "quality_drop"))
    if prior:
        _, reason = quality._transition("clear", prior[-1], current, prior[0] if len(prior) == 2 else None)
        if reason:
            check(state == "quality_drop")
            return dict(result, status="DROP")
    if current["signal"] != "clear" or state == "quality_drop":
        return dict(result, status="WATCH")
    return dict(result, status="STABLE")


def read(config, db_path, target_id, *, simulate=False, now=None, max_age_days=14, directory=Path(".")):
    """Use only the requested target. The caller must match and strip the two private binding fields."""
    try:
        now = int(time.time()) if now is None else integer(now, 0, 2**63 - 1)
        cutoff = now - integer(max_age_days, 1, 3650) * 86400
        check(type(simulate) is bool)
        schedule = monitor_config.parse(config, directory=directory)
        probe = next((p for p in schedule.probes if p.name == target_id), None)
        check(probe is not None and probe.case.name in quality.CASES)
        with closing(connect(Path(db_path), read_only=True)) as db:
            db.execute("BEGIN")
            return _inspect(db, probe, simulate, now, cutoff)
    except (
        sqlite3.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        RecursionError,
        OverflowError,
    ):
        raise ValueError("Проверьте журнал качества, режим, настройки и метку маршрута.") from None
