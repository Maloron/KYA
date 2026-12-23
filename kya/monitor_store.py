"""Local SQLite ledger. One coordinator per process, no open transaction during HTTPS."""

import hashlib
import sqlite3
import time

from . import core, economy_report, monitor_stats, quality, window
from .monitor_config import check, usd

_SCHEMA = (
    "CREATE TABLE kya_monitor(mode TEXT NOT NULL, version INTEGER NOT NULL)",
    "CREATE TABLE bindings(env TEXT PRIMARY KEY, origin TEXT NOT NULL)",
    """CREATE TABLE daily(day INTEGER PRIMARY KEY, max_calls INTEGER, budget INTEGER,
        calls INTEGER DEFAULT 0, reserve INTEGER DEFAULT 0)""",
    """CREATE TABLE targets(
        target TEXT PRIMARY KEY, signature TEXT NOT NULL, model TEXT, api TEXT, scenario TEXT,
        interval INTEGER, due INTEGER, busy_until INTEGER DEFAULT 0, pending INTEGER, ended INTEGER,
        gaps INTEGER DEFAULT 0,
        state TEXT DEFAULT 'unknown', incident_start INTEGER, blocked TEXT DEFAULT 'ready'
    )""",
    """CREATE TABLE samples(
        id INTEGER PRIMARY KEY, target TEXT NOT NULL REFERENCES targets(target), at INTEGER NOT NULL,
        outcome TEXT, http INTEGER, reason TEXT, calls INTEGER NOT NULL, reserve INTEGER NOT NULL,
        headers_ms REAL, ttft_ms REAL, total_ms REAL, output_tokens INTEGER, tps REAL, stream_tps REAL,
        skipped INTEGER DEFAULT 0, exclude_from_baseline INTEGER DEFAULT 0
    )""",
    "CREATE INDEX sample_history ON samples(target, id)",
    "CREATE INDEX sample_time ON samples(target,at)",
    """CREATE TABLE events(
        id INTEGER PRIMARY KEY, target TEXT NOT NULL REFERENCES targets(target), at INTEGER NOT NULL,
        previous TEXT, state TEXT, delivery TEXT
    )""",
)
_NORMAL = {"healthy", "unknown"}


def _check_tool_input_format(target, value):
    check(
        target["api"] == "messages"
        and target["scenario"] in core.MESSAGES_TOOL_STREAMS
        and isinstance(value, str)
        and value in core.TOOL_INPUT_FORMAT
    )


def connect(path, *, read_only=False):
    uri = path.resolve().as_uri() + ("?mode=ro" if read_only else "?mode=rwc")
    db = sqlite3.connect(uri, uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


class Ledger:
    def __init__(self, db):
        self.db = db

    def initialize(self, schedule, mode, *, now=None):
        now = int(time.time()) if now is None else now
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                for sql in _SCHEMA:
                    db.execute(sql)
                db.execute("INSERT INTO kya_monitor VALUES (?, 1)", (mode,))
            economy_report.install(db, mode)
            if not any(r["name"] == "tool_input_format" for r in db.execute("PRAGMA table_info(samples)")):
                db.execute("ALTER TABLE samples ADD COLUMN tool_input_format TEXT")
            if any(p.case.name in quality.CASES for p in schedule.probes):
                quality.install(db)
            for p in schedule.probes:
                # Bind the key slot to a single origin across runs, without storing secrets or URLs.
                env = hashlib.sha256(p.endpoint.env.encode()).hexdigest()
                origin = hashlib.sha256(f"{p.endpoint.host}:{p.endpoint.port or 443}".encode()).hexdigest()
                db.execute("INSERT OR IGNORE INTO bindings VALUES (?,?)", (env, origin))
                check(db.execute("SELECT origin FROM bindings WHERE env=?", (env,)).fetchone()[0] == origin)
                # Align only the first slot. Restarts keep pending work and the original phase.
                offset = p.utc_offset_sec
                due = None if offset is None else now + (offset - now) % p.interval
                db.execute(
                    "INSERT OR IGNORE INTO targets(target,signature,model,api,scenario,interval,due) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (p.name, p.signature, p.target.model, p.target.api, p.case.name, p.interval, due),
                )
                check(self._target(p.name)["signature"] == p.signature)
                if p.audit:
                    db.execute("UPDATE targets SET audited=1 WHERE target=?", (p.name,))

    def _target(self, name):
        return self.db.execute("SELECT * FROM targets WHERE target=?", (name,)).fetchone()

    def slots(self):
        return {
            r["target"]: max(r["due"] or 0, r["busy_until"])
            for r in self.db.execute("SELECT target,due,busy_until FROM targets")
        }

    def claim(self, p, schedule, now, *, configured):
        """Reserve all turns in one write transaction. Never replay a missed request."""
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            target = self._target(p.name)
            due = target["due"] if target["due"] is not None else now
            if max(due, target["busy_until"]) > now:
                return None
            if target["pending"] is not None:
                # The worker may have died after sending the request. Retain the full reserve.
                db.execute(
                    "UPDATE samples SET outcome='unknown',reason='interrupted' WHERE id=?",
                    (target["pending"],),
                )
            missed = (now - due) // p.interval
            next_due = due + (missed + 1) * p.interval
            day = now // 86400
            db.execute(
                "INSERT OR IGNORE INTO daily(day,max_calls,budget) VALUES (?,?,?)",
                (day, schedule.calls, schedule.budget),
            )
            limits = db.execute("SELECT * FROM daily WHERE day=?", (day,)).fetchone()
            check(limits["max_calls"] == schedule.calls and limits["budget"] == schedule.budget)
            calls = p.case.calls
            block = None
            if not configured:
                block = "config"
            elif (
                limits["calls"] + calls > schedule.calls
                or limits["reserve"] + limits["extra"] + calls * p.reserve > schedule.budget
            ):
                block = "budget"
            if block:
                calls = 0
            db.execute(
                "UPDATE daily SET calls=calls+?,reserve=reserve+? WHERE day=?",
                (calls, calls * p.reserve, day),
            )
            gaps = 0
            if missed:
                # Compact all missed slots into one gap ending at the last missed timestamp.
                last = next_due - 2 * p.interval
                reason = "overlap" if target["ended"] is not None and last <= target["ended"] else "missed"
                if reason == "missed":
                    gaps = target["gaps"] + 1
                db.execute(
                    "INSERT INTO samples(target,at,outcome,calls,reserve,skipped,reason) "
                    "VALUES (?,?,'missed',0,0,?,?)",
                    (p.name, last, missed, reason),
                )
            sid = db.execute(
                "INSERT INTO samples(target,at,calls,reserve) VALUES (?,?,?,?)",
                (p.name, now, calls, calls * p.reserve),
            ).lastrowid
            db.execute(
                "UPDATE targets SET due=?,busy_until=?,pending=?,gaps=? WHERE target=?",
                (next_due, now + p.timeout * calls + p.pauses + 30, sid, gaps, p.name),
            )
            return sid, block, missed

    def _recent(self, name, before, limit, *, baseline=False):
        rows = self.db.execute(
            "SELECT * FROM samples WHERE target=? AND id<? AND reason IS NOT 'overlap' "
            "AND (?=0 OR exclude_from_baseline=0) ORDER BY id DESC LIMIT ?",
            (name, before, baseline, limit),
        ).fetchall()
        return rows[::-1]

    def reference(self, name, anchor, pair):
        return self._recent(name, anchor or pair[0]["id"], monitor_stats.HISTORY - 2, baseline=True)

    def finish(self, p, sid, result, *, ended, notify=False):
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            target = self._target(p.name)
            check(target["pending"] == sid)
            if "tool_input_format" in result:
                _check_tool_input_format(target, result["tool_input_format"])
            slot = db.execute("SELECT at,calls FROM samples WHERE id=?", (sid,)).fetchone()
            unused = slot["calls"] - result["calls"]
            updated = db.execute(
                """UPDATE samples SET outcome=:outcome,http=:http,reason=:reason,calls=:calls,
                reserve=:reserve,headers_ms=:headers_ms,ttft_ms=:ttft_ms,total_ms=:total_ms,
                output_tokens=:output_tokens,tps=:tps,stream_tps=:stream_tps,tool_input_format=:tool_input_format
                WHERE id=:id AND :calls BETWEEN 0 AND calls""",
                dict(
                    result,
                    id=sid,
                    reserve=result["calls"] * p.reserve,
                    tool_input_format=result.get("tool_input_format"),
                ),
            )
            check(updated.rowcount == 1)
            extra = result.get("economics", {}).get("reserve_overrun_micros", 0)
            # A guard, not a balance. No need to reserve beyond the largest possible daily limit.
            db.execute(
                "UPDATE daily SET calls=calls-?,reserve=reserve-?,extra=min(budget+1,extra+?) WHERE day=?",
                (unused, unused * p.reserve, min(extra, 10**13), slot["at"] // 86400),
            )
            previous = target["state"]
            anchor = target["incident_start"]
            history = self._recent(p.name, sid + 1, 2)
            if p.case.name in quality.CASES:
                audit = quality.record(db, target, sid, history, result.get("quality"))
                if "quality" in result:
                    result["quality"]["state"] = audit
            else:
                audit = economy_report.record(db, target, sid, history, result.get("economics"))
            history = self.reference(p.name, anchor, history) + history
            state = monitor_stats.detect(
                history,
                previous=previous,
                max_total_ms=p.max_total_ms,
                max_ttft_ms=p.max_ttft_ms,
                min_stream_tps=p.min_stream_tps,
            )
            if state in _NORMAL:
                anchor = None
            elif anchor is None:
                anchor = history[-2]["id"]
                db.execute("UPDATE samples SET exclude_from_baseline=1 WHERE id=?", (anchor,))
            if anchor is not None or previous not in _NORMAL:
                db.execute("UPDATE samples SET exclude_from_baseline=1 WHERE id=?", (sid,))
            blocked = result["outcome"] if result["outcome"] in ("config", "budget") else "ready"
            if blocked == "ready" and target["gaps"] >= 2:
                blocked = "lagging"
            events = []
            at = history[-1]["at"]
            for old, new in (
                (previous, state),
                (target["blocked"], blocked),
                (target["audit_state"], audit),
            ):
                if (
                    new == old
                    or (old in _NORMAL and new in _NORMAL)
                    or (old == "unknown" and new == "clear")
                ):
                    continue
                delivery = "pending" if notify else "local"
                eid = db.execute(
                    "INSERT INTO events(target,at,previous,state,delivery) VALUES (?,?,?,?,?)",
                    (p.name, at, old, new, delivery),
                ).lastrowid
                events.append(
                    {
                        "id": eid,
                        "target": p.name,
                        "at": at,
                        "previous": old,
                        "state": new,
                        "delivery": delivery,
                    }
                )
            db.execute(
                """UPDATE targets SET state=?,incident_start=?,blocked=?,ended=?,audit_state=?,busy_until=0,pending=NULL
                          WHERE target=?""",
                (state, anchor, blocked, ended, audit, p.name),
            )
            return dict(
                target=p.name,
                sample=sid,
                at=at,
                state=state,
                reserve_usd=usd(p.reserve * result["calls"]),
                events=events,
                **result,
            )

    def delivered(self, event, sent):
        event["delivery"] = "sent" if sent else "failed"
        with self.db as db:
            db.execute("UPDATE events SET delivery=? WHERE id=?", (event["delivery"], event["id"]))

    def report(self, now, since, name=None, *, tail=0, compare=False):
        with self.db as db:
            db.execute("BEGIN")
            mode, version = db.execute("SELECT * FROM kya_monitor").fetchone()
            check(mode in ("simulate", "send") and version in (1, 2))
            daily = db.execute("SELECT * FROM daily WHERE day=?", (now // 86400,)).fetchone()
            data = {
                "mode": mode,
                "at": now,
                "since": since,
                "daily_calls_reserved": daily["calls"] if daily else 0,
                "daily_reserve_usd": usd(daily["reserve"] if daily else 0),
                "daily_extra_guard_usd": usd(daily["extra"] if version == 2 and daily else 0),
                "daily_calls_limit": daily["max_calls"] if daily else None,
                "daily_budget_usd": usd(daily["budget"]) if daily else None,
                "targets": [],
            }
            if compare:
                start = since - (now - since + 1)
                data["previous_window"] = {"since": start, "at": since - 1}
            for t in db.execute("SELECT * FROM targets ORDER BY target"):
                if name is None or name == t["target"]:
                    info = self._summary(t, since, now, tail)
                    if compare:
                        previous = self._summary(t, start, since - 1, 0)
                        info["comparison"] = window.compare(previous, info)
                    data["targets"].append(info)
            check(name is None or data["targets"])
            data["events"] = [
                dict(e)
                for e in db.execute(
                    "SELECT * FROM events WHERE at BETWEEN ? AND ? AND (? IS NULL OR target=?) ORDER BY id DESC LIMIT 100",
                    (since, now, name, name),
                )
            ]
            return data

    def _summary(self, t, since, now, tail):
        info = {k: t[k] for k in ("target", "model", "api", "scenario", "state", "blocked", "due")}
        if dict(t).get("audited"):
            info["economics"] = economy_report.summary(self.db, t, since, now, tail)
        if t["scenario"] in quality.CASES:
            info["quality"] = quality.summary(self.db, t, since, now, tail)
        rows = self.db.execute(
            "SELECT * FROM samples WHERE target=? AND at BETWEEN ? AND ? ORDER BY id",
            (t["target"], since, now),
        ).fetchall()
        stats = monitor_stats.summary(r for r in rows if r["outcome"] is not None)
        if t["scenario"] == "reject_limit.json":
            stats.update(availability_n=0, availability_pct=None)
        extra = sum(min(r["skipped"] - 1, (r["at"] - since) // t["interval"]) for r in rows if r["skipped"])
        # A compact gap is stamped at its LAST missed slot. It may straddle the right boundary.
        following = self.db.execute(
            "SELECT at,skipped FROM samples WHERE target=? AND at>? ORDER BY at,id LIMIT 1",
            (t["target"], now),
        ).fetchone()
        if following and following["skipped"]:
            slots = min(following["skipped"], (following["at"] - since) // t["interval"] + 1)
            after = (following["at"] - now - 1) // t["interval"] + 1
            extra += max(0, slots - after)
        if extra:
            stats["samples"] += extra
            stats["outcomes"]["missed"] = stats["outcomes"].get("missed", 0) + extra
        fields = (
            "at",
            "outcome",
            "http",
            "reason",
            "calls",
            "headers_ms",
            "ttft_ms",
            "total_ms",
            "output_tokens",
            "tps",
            "stream_tps",
            "skipped",
        )
        points = []
        for sample in rows[-max(tail, 1) :]:
            row = dict(sample)
            point = {k: row[k] for k in fields}
            # Read-only history can open ledgers from before this optional column.
            if (form := row.get("tool_input_format")) is not None:
                _check_tool_input_format(t, form)
                point["tool_input_format"] = form
            points.append(point)
        if tail:
            info["recent"] = points
        return dict(
            info,
            **stats,
            pending=t["pending"] is not None,
            latest=points[-1] if points else None,
            overdue=t["due"] is None or max(t["due"], t["busy_until"]) < now,
        )
