"""Transactions for one KYA service installation. No worker runs while a transaction is open."""

import json
from contextlib import closing, contextmanager
from datetime import datetime, timezone

from . import billing
from .common import parse_json
from .monitor_store import connect

SCHEMA = (
    """CREATE TABLE service_meta(
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL,
        mode TEXT NOT NULL, revision INTEGER NOT NULL, settings TEXT,
        active_since INTEGER, last_tick INTEGER)""",
    """CREATE TABLE service_jobs(
        id INTEGER PRIMARY KEY, slot TEXT UNIQUE NOT NULL, revision INTEGER NOT NULL,
        target TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, api TEXT NOT NULL,
        kind TEXT NOT NULL, scheduled INTEGER NOT NULL, expires INTEGER NOT NULL,
        created INTEGER NOT NULL, started INTEGER, deadline INTEGER, finished INTEGER, status TEXT NOT NULL, reason TEXT,
        planned_calls INTEGER NOT NULL, usd TEXT NOT NULL, calls INTEGER, event TEXT NOT NULL,
        result TEXT, trend TEXT)""",
    "CREATE INDEX service_queue ON service_jobs(status, scheduled, id)",
    "CREATE INDEX service_target ON service_jobs(target, id DESC)",
    "CREATE UNIQUE INDEX service_running ON service_jobs(target) WHERE status='RUNNING'",
    """CREATE TABLE service_budget(
        month TEXT PRIMARY KEY, calls INTEGER NOT NULL, units TEXT NOT NULL)""",
)


class Conflict(ValueError):
    """The caller must reload the current configuration or job state."""


class NotFound(ValueError):
    """No matching job or configuration."""


def encode(data):
    return json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc)


def month_of(ts):
    return utc(ts).date().isoformat()[:7]


@contextmanager
def transaction(path, mode, *, write=False, create=False):
    if not create and not path.is_file():
        raise NotFound("not configured")
    with closing(connect(path, read_only=not write)) as db, db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        db.execute("PRAGMA trusted_schema=OFF")
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='service_meta' AND type='table'"
        ).fetchone():
            if not create or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                raise Conflict("use a separate service ledger")
            for sql in SCHEMA:
                db.execute(sql)
            db.execute("INSERT INTO service_meta VALUES (1,2,?,0,NULL,NULL,NULL)", (mode,))
        meta = db.execute("SELECT * FROM service_meta WHERE singleton=1").fetchone()
        if not meta or meta["version"] != 2 or meta["mode"] != mode:
            raise Conflict("different ledger version or execution mode")
        yield db, meta


def snapshot(meta):
    return {
        "format": "kya.service.settings/1",
        "mode": meta["mode"],
        "revision": meta["revision"],
        "enabled": meta["active_since"] is not None,
        "active_since": meta["active_since"],
        "settings": parse_json(meta["settings"]) if meta["settings"] else None,
    }


def budget(db, month):
    item = db.execute("SELECT calls,units FROM service_budget WHERE month=?", (month,)).fetchone()
    return (item["calls"], int(item["units"])) if item else (0, 0)


def reserve(db, settings, job, now):
    # Store fixed-point units as decimal text. Valid plan amounts may exceed SQLite int64.
    month = month_of(now)
    calls, units = budget(db, month)
    calls += job["planned_calls"]
    units += billing._units(job["usd"])
    if settings["monthly_calls"] is not None and calls > settings["monthly_calls"]:
        return "call_limit"
    if settings["monthly_budget_usd"] is not None and units > billing._units(
        settings["monthly_budget_usd"]
    ):
        return "cost_limit"
    db.execute(
        """INSERT INTO service_budget VALUES (?,?,?) ON CONFLICT(month)
           DO UPDATE SET calls=excluded.calls, units=excluded.units""",
        (month, calls, str(units)),
    )
    return None


def weekly_key(target, scheduled):
    year, week, _ = utc(scheduled).isocalendar()
    return f"{target}:weekly:{year}-{week}"


def daily_count(db, target, ts):
    start = ts // 86400 * 86400
    return db.execute(
        """SELECT count(*) FROM service_jobs WHERE target=? AND kind='daily'
        AND scheduled>=? AND scheduled<? AND (started IS NOT NULL OR status='QUEUED')""",
        (target, start, start + 86400),
    ).fetchone()[0]


def enqueue(db, event, revision, now, scheduled, expires):
    slot = event["id"]
    if event["kind"] == "weekly":
        # A weekday edit must not cause another full run in the same ISO week.
        slot = weekly_key(event["target"], scheduled)
    if event["kind"] == "daily" and daily_count(db, event["target"], scheduled) >= 3:
        return None
    cursor = db.execute(
        """INSERT INTO service_jobs(slot,revision,target,provider,model,api,kind,scheduled,expires,created,
                    status,planned_calls,usd,event)
           VALUES(?,?,?,?,?,?,?,?,?,?,'QUEUED',?,?,?) ON CONFLICT(slot) DO NOTHING""",
        (
            slot,
            revision,
            event["target"],
            event["provider"],
            event["model"],
            event["api"],
            event["kind"],
            scheduled,
            expires,
            now,
            event["calls"],
            event["usd"],
            encode(event),
        ),
    )
    if cursor.rowcount:
        return cursor.lastrowid
    return None


def expire(db, now):
    expired = db.execute(
        """UPDATE service_jobs SET status='EXPIRED',reason='window_closed',finished=?
           WHERE status='QUEUED' AND expires<=?""",
        (now, now),
    ).rowcount
    unknown = db.execute(
        """UPDATE service_jobs SET status='UNKNOWN',reason='worker_lost',finished=?
           WHERE status='RUNNING' AND deadline<=?""",
        (now, now),
    ).rowcount
    return expired, unknown


def public(row, *, detail=False):
    item = {
        key: row[key]
        for key in (
            "id",
            "revision",
            "provider",
            "target",
            "model",
            "api",
            "kind",
            "status",
            "reason",
            "scheduled",
            "created",
            "started",
            "finished",
            "planned_calls",
            "calls",
        )
    }
    item["estimated_usd"] = row["usd"]
    item["reserved_usd"] = row["usd"] if row["started"] is not None else "0"
    item["quality"] = parse_json(row["trend"]) if row["trend"] else None
    if item["quality"]:
        item["quality"].pop("_binding", None)
    result = parse_json(row["result"]) if row["result"] else None
    item["verdict"] = result.get("trust", {}).get("status") if result else None
    item["elapsed_ms"] = result["elapsed_ms"] if result else None
    item["checks"] = {s["kind"]: s["status"] for s in result["steps"]} if result else {}
    if detail:
        item["event"] = parse_json(row["event"])
        item["result"] = result
    return item


def lookup(db, job_id):
    row = db.execute("SELECT * FROM service_jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise NotFound("job not found")
    return row
