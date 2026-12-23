"""Bounded read-only view of active incidents, recent evidence and independent text controls."""

from collections import Counter, defaultdict

from . import monitor_stats, quality
from .common import parse_json
from .monitor_config import check
from .monitor_store import Ledger
from .reserve import checked_observations, today_status

_SAMPLE = ("id", "at", "outcome", "http", "calls", "ttft_ms", "total_ms", "stream_tps")
_NORMAL = {"healthy", "unknown", "clear"}
_AUDIT = {"excess_input", "excess_output", "usage_excess", "no_reuse", "invalid_usage", "quality_drop"}


def _incident(db, name, state):
    check(state in monitor_stats._INCIDENTS or state in _AUDIT)
    event = db.execute(
        "SELECT id,at FROM events WHERE target=? AND state=? ORDER BY id DESC LIMIT 1", (name, state)
    ).fetchone()
    if event:
        check(
            type(event["id"]) is int and event["id"] > 0 and type(event["at"]) is int and event["at"] >= 0
        )
    return {
        "state": state,
        "event": event["id"] if event else None,
        "confirmed_at": event["at"] if event else None,
    }


def _sample(row, p, now):
    """SQLite affinity alone cannot guarantee numeric values in a shared database."""
    check(type(row["id"]) is int and row["id"] > 0 and type(row["at"]) is int and 0 <= row["at"] <= now)
    check(row["outcome"] in monitor_stats._OUTCOMES)
    check(type(row["calls"]) is int and 0 <= row["calls"] <= p.case.calls)
    code = row["http"]
    check(code is None or (type(code) is int and 100 <= code <= 599))
    if row["outcome"] == "ok":
        check(row["calls"] == p.case.calls and (code in (400, 422) if p.case.rejection else code == 200))
    for metric in ("ttft_ms", "total_ms", "stream_tps"):
        check(row[metric] is None or monitor_stats._metric(row, metric) is not None)
    return {key: row[key] for key in _SAMPLE}


def _audit_flags(db, p, sid, calls):
    if p.case.name in quality.CASES:
        row = db.execute("SELECT payload FROM quality WHERE sample=?", (sid,)).fetchone()
        if not row:
            return ["missing_quality"]
        signal = parse_json(row["payload"])["signal"]
        return [] if signal == "clear" else ["check_quality"]
    if not p.audit:
        return []
    row = db.execute("SELECT payload FROM economics WHERE sample=?", (sid,)).fetchone()
    if not row:
        return ["missing_usage"]
    audit = parse_json(row["payload"])
    observations = checked_observations(p, audit, calls)
    issues = []
    if len(observations) < calls:
        issues.append("missing_usage")
    if audit["signal"] != "clear":
        issues.append("check_usage")
    if p.audit.tariff and sum(r["cost_status"] == "ok" for r in observations) != calls:
        issues.append("missing_price")
    if audit["reserve_overrun_micros"]:
        issues.append("over_reserve")
    return issues


def _inspect(ledger, p, now, simulate):
    t = ledger._target(p.name)
    check(t is not None and t["signature"] == p.signature)
    check(t["blocked"] in ("ready", "config", "lagging", "budget"))
    check(t["due"] is None or (type(t["due"]) is int and t["due"] >= 0))
    states = [t["state"], t["audit_state"]]
    incidents = [_incident(ledger.db, p.name, state) for state in states if state not in _NORMAL]
    # A worker may have reserved the next slot. A pending sample is not a new verdict.
    before = t["pending"] or 2**63 - 1
    pair = [_sample(row, p, now) for row in ledger._recent(p.name, before, 2)]
    latest = pair[-1] if pair else None
    blocked, watch = [], []
    if t["blocked"] != "ready":
        blocked.append(t["blocked"])
    if t["pending"] is not None:
        if now >= t["busy_until"]:
            blocked.append("stalled")
    elif t["due"] is not None and now > t["due"] + min(60, p.interval):
        blocked.append("overdue")
    if latest is None:
        watch.append("no_data")
    else:
        if latest["outcome"] == "ok":
            history = ledger.reference(p.name, t["incident_start"], pair)
            limits = monitor_stats.thresholds(history, p.max_total_ms, p.max_ttft_ms, p.min_stream_tps)
            if not simulate:
                flags = monitor_stats._signals(latest, limits, t["state"])
                if latest["total_ms"] is None or (p.case.stream and latest["ttft_ms"] is None):
                    watch.append("missing_timing")
                    flags.discard("unknown")
                watch.extend(sorted(flags - {"healthy"}))
                if p.case.name == "speed.sse" and latest["stream_tps"] is None:
                    watch.append("missing_speed")
        else:
            watch.append(monitor_stats._outcome(latest))
        if latest["calls"]:
            watch.extend(_audit_flags(ledger.db, p, latest["id"], latest["calls"]))
    status = "INCIDENT" if incidents else "BLIND" if blocked else "CHECK" if watch else "OK"
    return {
        "target": p.name,
        "model": p.target.model,
        "api": p.target.api,
        "scenario": p.case.name,
        "status": status,
        "incidents": incidents,
        "blocked": blocked,
        "watch": watch,
        "due": t["due"],
        "pending": t["pending"] is not None,
        "recent": pair,
        "text_controls": [],
    }


def _binding(p):
    # Compare in memory only. Endpoint includes credential slot, upstream ID, path and auth mode.
    return (
        p.endpoint,
        p.target.api,
        p.target.model,
        p.case.stream,
        p.target.stream_profile,
        p.include_usage,
        p.tokens,
        p.timeout,
    )


def review(db, schedule, now):
    mode, version = db.execute("SELECT * FROM kya_monitor").fetchone()
    check(mode in ("simulate", "send") and version == 2)
    today = today_status(db, schedule, now, version)
    ledger = Ledger(db)
    controls = defaultdict(list)
    rows = []
    for p in schedule.probes:
        item = _inspect(ledger, p, now, mode == "simulate")
        rows.append(item)
        if (
            p.case.name in ("text.json", "text.sse")
            and item["status"] == "OK"
            and not item["pending"]
            and item["due"] >= now
        ):
            controls[_binding(p)].append(item)

    for p, item in zip(schedule.probes, rows):
        if not item["incidents"] or item["blocked"] or p.case.name in ("text.json", "text.sse"):
            continue
        times = [e["confirmed_at"] for e in item["incidents"]]
        if None in times:
            continue
        for other in controls[_binding(p)]:
            last = other["recent"][-1]
            if last["at"] >= max(times) and now - last["at"] <= p.interval:
                item["text_controls"].append(
                    {"target": other["target"], "at": last["at"], "sample": last["id"]}
                )
    counts = Counter(item["status"] for item in rows)
    return {
        "format": "kya.triage/1",
        "mode": mode,
        "at": now,
        "today": today,
        "attention": len(rows) - counts["OK"],
        "counts": dict(counts),
        "targets": rows,
    }
