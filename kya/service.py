"""Opt-in service backend. Only an explicit host tick can dispatch a check."""

import time
from datetime import datetime
from pathlib import Path

from . import baseline, billing, service_checks, service_history, service_plan, service_trust, trust
from . import service_store as store
from .common import label, parse_json
from .monitor_config import integer
from .service_adapter import ProviderAdapter
from .service_store import Conflict, NotFound

_MAX_ID = 2**63 - 1
_STATES = {"QUEUED", "RUNNING", "PASS", "FAIL", "INCOMPLETE", "EXPIRED", "CANCELLED", "BLOCKED", "UNKNOWN"}


def _revision(meta, revision):
    if integer(revision, 0, _MAX_ID) != meta["revision"]:
        raise Conflict("reload settings")


def _route(row):
    return row["provider"], row["target"], row["model"], row["api"]


class Service:
    """One local installation. Never accept a database path, clock or adapter from an HTTP client."""

    def __init__(
        self,
        path,
        *,
        adapters=None,
        references=None,
        clock=time.time,
        timeout_sec=3600,
        max_transient_failures=3,
    ):
        if references is not None and not isinstance(references, service_trust.ReferenceBank):
            raise ValueError("invalid reference bank")
        self._references = references
        self.path = Path(path).resolve()
        self._clock = clock
        self.timeout = integer(timeout_sec, 1, 86400)
        self.max_transient_failures = integer(max_transient_failures, 1, 10)
        self.mode = "simulation" if adapters is None else "adapter"
        self._adapters = {} if adapters is None else dict(adapters)
        if any(value is None for value in self._adapters.values()):
            raise ValueError("invalid adapter")

    def _time(self):
        return integer(int(self._clock()), 0, 253402214399)

    def _db(self, **kw):
        return store.transaction(self.path, self.mode, **kw)

    def settings(self):
        if not self.path.exists() or self.path.stat().st_size == 0:
            return {
                "format": "kya.service.settings/1",
                "revision": 0,
                "enabled": False,
                "active_since": None,
                "mode": self.mode,
                "settings": None,
            }
        with self._db() as (_, meta):
            return store.snapshot(meta)

    def configure(self, settings, *, expected_revision):
        """Replacing the configuration always pauses execution and cancels unclaimed work."""
        config = service_plan.parse(settings)
        if self.mode == "adapter" and any(
            row["enabled"] and (row["provider"], row["id"], row["model"], row["api"]) not in self._adapters
            for row in config["targets"]
        ):
            raise ValueError("unbound target")
        return self._change(expected_revision, False, config)

    def set_enabled(self, enabled, *, expected_revision):
        if type(enabled) is not bool:
            raise ValueError("expected boolean")
        return self._change(expected_revision, enabled, None)

    def _change(self, revision, enabled, config):
        if config is not None and not self.path.exists():
            _revision({"revision": 0}, revision)
        with self._db(write=True, create=config is not None) as (db, meta):
            _revision(meta, revision)
            if config is None and enabled == (meta["active_since"] is not None):
                return store.snapshot(meta)
            now = self._time()
            db.execute(
                """UPDATE service_jobs SET status='CANCELLED', reason='settings_changed',finished=?
                          WHERE status='QUEUED'""",
                (now,),
            )
            db.execute(
                """UPDATE service_meta SET settings=?,revision=revision+1,active_since=?,last_tick=NULL""",
                (
                    store.encode(config) if config is not None else meta["settings"],
                    now if enabled else None,
                ),
            )
            return store.snapshot(db.execute("SELECT * FROM service_meta").fetchone())

    def forecast(self, month, *, include_onboarding=False, margin_pct=20):
        snapshot = self.settings()
        if not snapshot["settings"]:
            raise NotFound("not configured")
        result = service_plan.plan(
            snapshot["settings"], month, include_onboarding=include_onboarding, margin_pct=margin_pct
        )
        return {**result, "revision": snapshot["revision"], "enabled": snapshot["enabled"]}

    def onboard(self, target, *, expected_revision):
        """Explicit request only. Duplicate submissions on the same UTC day reference the same job."""
        if not baseline.valid_tag(target):
            raise ValueError("invalid target")
        with self._db(write=True) as (db, meta):
            _revision(meta, expected_revision)
            if meta["active_since"] is None:
                raise Conflict("paused")
            now = self._time()
            config = parse_json(meta["settings"])
            row = next((t for t in config["targets"] if t["id"] == target and t["enabled"]), None)
            if row is None:
                raise NotFound("unknown or disabled target")
            config["targets"] = [row]
            (event,) = service_plan.events(config, store.utc(now).date().isoformat(), onboarding=True)
            # Keep the UTC day as the idempotency key, but retain the actual request time.
            event["at"] = store.utc(now).isoformat().replace("+00:00", "Z")
            event["weekly_slot"] = service_plan.next_slots(config, now)[0]["weekly"]
            jid = store.enqueue(db, event, meta["revision"], now, now, now + config["grace_sec"])
            if jid is None:
                old = db.execute("SELECT * FROM service_jobs WHERE slot=?", (event["id"],)).fetchone()
                if _route(old) != _route(event) or old["revision"] != meta["revision"]:
                    raise Conflict("already scheduled for this day")
                jid = old["id"]
            return {"mode": self.mode, "job": store.public(store.lookup(db, jid))}

    def _schedule(self):
        if not self.path.exists() or self.path.stat().st_size == 0:
            return {
                "mode": self.mode,
                "enabled": False,
                "revision": 0,
                "queued": 0,
                "expired": 0,
                "unknown": 0,
                "jobs": [],
            }
        with self._db(write=True) as (db, meta):
            now = self._time()
            expired, lost = store.expire(db, now)
            report = {
                "mode": self.mode,
                "enabled": meta["active_since"] is not None,
                "revision": meta["revision"],
                "queued": 0,
                "expired": expired,
                "unknown": lost,
                "jobs": [],
            }
            if not report["enabled"]:
                return report
            if now < max(meta["active_since"], meta["last_tick"] or 0):
                raise Conflict("clock moved backwards")
            config = parse_json(meta["settings"])
            # Polls can be repeated or delayed. Never replay a backlog after downtime.
            for event in service_plan.events(config, store.utc(now).date().isoformat()):
                slot = int(datetime.fromisoformat(event["at"].replace("Z", "+00:00")).timestamp())
                expires = slot + config["grace_sec"]
                if meta["active_since"] <= slot <= now < expires and store.enqueue(
                    db, event, meta["revision"], now, slot, expires
                ):
                    report["queued"] += 1
            db.execute("UPDATE service_meta SET last_tick=?", (now,))
            return report

    def _claim(self, revision):
        with self._db(write=True) as (db, meta):
            if meta["revision"] != revision or meta["active_since"] is None:
                return None
            now = self._time()
            if now < meta["last_tick"]:
                raise Conflict("clock moved backwards")
            job = db.execute(
                """SELECT * FROM service_jobs j WHERE j.status='QUEUED' AND j.scheduled<=?
                        AND j.revision=? AND NOT EXISTS (
                            SELECT 1 FROM service_jobs k WHERE k.status='RUNNING' AND k.target=j.target)
                        ORDER BY j.scheduled,j.id LIMIT 1""",
                (now, revision),
            ).fetchone()
            if job is None:
                return None
            if job["expires"] <= now:
                reason = "window_closed"
            elif self.mode == "adapter" and _route(job) not in self._adapters:
                reason = "unbound_target"
            elif (
                self._references is not None
                and job["kind"] != "daily"
                and not service_trust.allowed(self._adapters.get(_route(job)), parse_json(job["event"]))
            ):
                reason = "invalid_plan"
            else:
                reason = store.reserve(db, parse_json(meta["settings"]), job, now)
            if reason:
                state = "EXPIRED" if reason == "window_closed" else "BLOCKED"
                db.execute(
                    "UPDATE service_jobs SET status=?,reason=?,finished=? WHERE id=?",
                    (state, reason, now, job["id"]),
                )
            else:
                db.execute(
                    "UPDATE service_jobs SET status='RUNNING',started=?,deadline=? WHERE id=?",
                    (now, now + self.timeout, job["id"]),
                )
            return store.lookup(db, job["id"])

    def _finish(self, job, result, capture=None):
        with self._db(write=True) as (db, meta):
            current = store.lookup(db, job["id"])
            if current["status"] != "RUNNING":
                return current
            now = self._time()
            if now >= job["deadline"] or now < job["started"]:
                db.execute(
                    "UPDATE service_jobs SET status='UNKNOWN',reason='deadline',finished=? WHERE id=?",
                    (now, job["id"]),
                )
            else:
                schedule = None
                if capture and job["revision"] == meta["revision"]:
                    targets = parse_json(meta["settings"])["targets"]
                    schedule = service_plan._cadence([t for t in targets if t["id"] == job["target"]])
                trend = service_history.trend(
                    db,
                    job,
                    result,
                    binding=capture.binding() if capture else None,
                    eligible=not capture
                    or (
                        schedule is not None
                        and not capture.conflict()
                        and result.get("reason") not in ("dispatch_cancelled", "invalid_plan")
                    ),
                )
                if trend:
                    result["trust"] = service_trust.conclude(
                        self._references, capture, result, trend, schedule
                    )
                db.execute(
                    """UPDATE service_jobs SET status=?,reason=?,finished=?,calls=?,result=?,trend=?
                              WHERE id=?""",
                    (
                        result["status"],
                        result.get("reason"),
                        now,
                        result["calls"],
                        store.encode(result),
                        store.encode(trend) if trend else None,
                        job["id"],
                    ),
                )
            return store.lookup(db, job["id"])

    def tick(self, *, limit=100):
        """One bounded worker iteration. No sleep, implicit scheduler, provider discovery or retry."""
        integer(limit, 1, 1000)
        report = self._schedule()
        if report["enabled"]:
            for _ in range(limit):
                job = self._claim(report["revision"])
                if job is None:
                    break
                if job["status"] == "RUNNING":
                    adapter = self._adapters.get(_route(job))
                    capture = None
                    if job["kind"] != "daily":
                        capture = service_trust.prepare(adapter, self._references)
                    guard = (
                        _Guard(self, job, capture.adapter if capture else adapter)
                        if adapter is not None
                        else None
                    )
                    result = service_checks.execute(
                        parse_json(job["event"]),
                        guard,
                        capture=capture,
                        max_transient_failures=self.max_transient_failures,
                    )
                    job = self._finish(job, result, capture)
                report["jobs"].append(store.public(job))
        return report

    def work_until(self, stop, *, poll_seconds=30, batch_size=100):
        """Run in the calling worker until its Event is set. Never start threads or register timers."""
        integer(poll_seconds, 1, 3600)
        integer(batch_size, 1, 1000)
        while not stop.is_set():
            report = self.tick(limit=batch_size)
            if len(report["jobs"]) < batch_size:
                stop.wait(poll_seconds)

    def detail(self, job_id):
        integer(job_id, 1, _MAX_ID)
        with self._db() as (db, _):
            return {"mode": self.mode, "job": store.public(store.lookup(db, job_id), detail=True)}

    def history(
        self, *, limit=50, before=None, provider=None, target=None, kind=None, status=None, verdict=None
    ):
        integer(limit, 1, 200)
        where, params = [], []
        if before is not None:
            where.append("id < ?")
            params.append(integer(before, 1, _MAX_ID))
        if (kind is not None and kind not in ("daily", "weekly", "onboarding")) or (
            status is not None and status not in _STATES
        ):
            raise ValueError("invalid history filter")
        for key, value in (("target", target), ("provider", provider), ("kind", kind), ("status", status)):
            if value is not None:
                where.append(key + "=?")
                params.append(label(value))
        query = "SELECT * FROM service_jobs"
        if verdict is not None:
            if verdict not in trust._ACTIONS and verdict != "NOT_EVALUATED":
                raise ValueError("invalid verdict")
            where.append("json_extract(result, '$.trust.status')=?")
            params.append(verdict)
        if where:
            query += " WHERE " + " AND ".join(where)
        with self._db() as (db, _):
            rows = db.execute(query + " ORDER BY id DESC LIMIT ?", (*params, limit + 1)).fetchall()
            return {
                "mode": self.mode,
                "jobs": [store.public(r) for r in rows[:limit]],
                "next_before": rows[limit - 1]["id"] if len(rows) > limit else None,
            }

    def _upcoming(self, db, settings, now):
        slots = service_plan.next_slots(settings, now + 1)
        first_hours = {t["id"]: t["daily_hours"][0] for t in settings["targets"]}
        for item in slots:
            target = item["target"]
            if db.execute(
                "SELECT 1 FROM service_jobs WHERE slot=?", (store.weekly_key(target, item["weekly"]),)
            ).fetchone():
                item["weekly"] += 604800
            if store.daily_count(db, target, now) >= 3 and item["daily"] // 86400 == now // 86400:
                item["daily"] = (now // 86400 + 1) * 86400 + first_hours[target] * 3600
        return slots

    def overview(self):
        with self._db() as (db, meta):
            now = self._time()
            settings = parse_json(meta["settings"])
            month = store.month_of(now)
            calls, units = store.budget(db, month)
            totals = {
                r[0]: r[1] for r in db.execute("SELECT status,count(*) FROM service_jobs GROUP BY status")
            }
            active = meta["active_since"] is not None
            return {
                "format": "kya.service.overview/1",
                "mode": self.mode,
                "at": now,
                "revision": meta["revision"],
                "enabled": active,
                "last_tick": meta["last_tick"],
                "jobs_by_status": totals,
                "next_slots": self._upcoming(db, settings, now) if active else [],
                "month": month,
                "reserved_calls": calls,
                "reserved_usd": billing._format(units),
                "monthly_calls": settings["monthly_calls"],
                "monthly_budget_usd": settings["monthly_budget_usd"],
                "spent_usd": "0" if self.mode == "simulation" else None,
            }


class _Guard:
    """Check worker authority at each dispatch, including later rounds of a multi-step scenario."""

    def __init__(self, service, job, adapter):
        self.service, self.job, self.adapter = service, job, adapter

    def _check(self):
        with self.service._db() as (db, meta):
            now = self.service._time()
            if (
                meta["revision"] != self.job["revision"]
                or meta["active_since"] is None
                or not self.job["started"] <= now < self.job["deadline"]
                or store.month_of(now) != store.month_of(self.job["started"])
                or store.lookup(db, self.job["id"])["status"] != "RUNNING"
            ):
                raise service_checks.DispatchCancelled

    @property
    def detector(self):
        self._check()
        return self.adapter.detector

    def send(self, *args, **kwargs):
        self._check()
        if isinstance(self.adapter, ProviderAdapter):
            kwargs["before_dispatch"] = self._check
        return self.adapter.send(*args, **kwargs)

    @property
    def last_unscored_reason(self):
        return getattr(self.adapter, "last_unscored_reason", None)

    def ask(self, *args, **kwargs):
        self._check()
        if isinstance(self.adapter, ProviderAdapter):
            kwargs["before_dispatch"] = self._check
        return self.adapter.ask(*args, **kwargs)
