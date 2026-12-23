"""Exercise the API, durable queue and check executor together without network access."""

import io
import json
import socket
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import core, demo, quality, service_plan
from kya.service import Conflict, NotFound, Service
from kya.service_http import create_app

ROOT = Path(__file__).resolve().parents[1]
MONDAY = int(datetime.fromisoformat("2027-01-04T00:00:00+00:00").timestamp())
HOUR = 3600
DAY = 24 * HOUR
WEEK = 7 * DAY


@pytest.fixture
def lab(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected network")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    config = service_plan.parse(json.loads((ROOT / "cadence.example.json").read_text()))
    obj = SimpleNamespace(path=tmp_path / "test.sqlite", config=config, now=MONDAY)
    obj.clock = lambda: obj.now
    obj.service = Service(obj.path, clock=obj.clock)
    return obj


def activate(lab, *, settings=None):
    svc = lab.service
    cfg = svc.configure(settings or lab.config, expected_revision=0)
    assert not cfg["enabled"] and cfg["revision"] == 1
    assert svc.set_enabled(True, expected_revision=1)["revision"] == 2
    return svc


def test_http_ui_round_trip_and_worker_separation(lab):
    svc = lab.service
    app = create_app(svc, lambda environ, scope: scope in ("read", "write"))

    def call(method, path, expected=200, **body):
        result = []
        raw = json.dumps(body).encode() if body else b""
        url, _, query = path.partition("?")
        env = {
            "PATH_INFO": "/v1/" + url,
            "REQUEST_METHOD": method,
            "QUERY_STRING": query,
            "CONTENT_TYPE": "application/json",
            "CONTENT_LENGTH": str(len(raw)),
            "wsgi.input": io.BytesIO(raw),
        }
        payload = json.loads(b"".join(app(env, lambda code, headers: result.append(code))))
        assert int(result[0][:3]) == expected
        return payload

    assert call("GET", "settings")["revision"] == 0 and not lab.path.exists()
    call("PUT", "settings", revision=0, settings=lab.config)
    call("POST", "onboarding", 409, revision=1, target="sample-chat")
    assert svc.tick()["jobs"] == []
    call("PUT", "schedule", 409, revision=0, enabled=True)
    call("PUT", "schedule", revision=1, enabled=True)
    assert call("GET", "forecast?month=2027-01&include_onboarding=true")["summary"]["total"]["calls"] == 371
    posted = call("POST", "onboarding", 202, target="sample-chat", revision=2)
    assert posted["job"]["status"] == "QUEUED"
    assert call("POST", "onboarding", 202, target="sample-chat", revision=2) == posted
    call("POST", "tick", 404)
    assert call("GET", "overview")["reserved_calls"] == 0
    assert len(svc.tick()["jobs"]) == 3
    assert not svc.tick()["jobs"]
    page = call("GET", "jobs?limit=1")
    assert len(call("GET", "jobs?before=" + str(page["next_before"]))["jobs"]) == 2
    assert len(call("GET", "jobs?provider=vendor-b&status=PASS&kind=daily")["jobs"]) == 1
    detail = call("GET", "jobs/1")["job"]
    assert detail["checks"] == {"api": "PASS", "quality": "PASS", "dubias": "PASS"}
    assert detail["result"]["mode"] == "simulation" and detail["quality"]["graded"] == 8
    assert detail["result"]["steps"][-1]["identity"] == "NOT_EVALUATED"
    assert call("GET", "overview")["spent_usd"] == "0"
    call("GET", "jobs/1234", 404)
    call("GET", "jobs?limit=0", 400)
    call("PUT", "schedule", revision=2, enabled=False)
    assert not svc.tick()["enabled"]


def test_restart_revision_pause_stale_queue_and_replay(lab):
    svc = activate(lab)
    assert len(svc.tick(limit=1)["jobs"]) == 1
    svc = Service(lab.path, clock=lab.clock)
    assert svc.history(status="QUEUED")["jobs"][0]["id"] == 2
    with pytest.raises(Conflict):
        svc.configure(lab.config, expected_revision=1)
    assert svc.configure(lab.config, expected_revision=2)["revision"] == 3
    assert not svc.tick()["enabled"]
    assert svc.detail(2)["job"]["status"] == "CANCELLED"
    svc.set_enabled(True, expected_revision=3)
    assert svc.tick()["jobs"] == []
    lab.now += 9 * HOUR
    assert not svc.tick()["jobs"]
    lab.now += 7 * HOUR
    assert len(svc.tick()["jobs"]) == 2
    assert svc.overview()["reserved_calls"] == 3
    lab.now -= 1
    with pytest.raises(Conflict):
        svc.tick()


def test_never_backfill_on_activation_and_expire_queue(lab):
    lab.now += 10
    svc = activate(lab)
    assert not svc.tick()["jobs"]
    svc.onboard("sample-chat", expected_revision=2)
    lab.now += lab.config["grace_sec"]
    assert svc.tick()["expired"] == 1
    assert svc.detail(1)["job"]["status"] == "EXPIRED"
    assert svc.overview()["reserved_calls"] == 0
    with pytest.raises(NotFound):
        svc.onboard("missing", expected_revision=2)


def test_durable_reservation_after_interruption(lab):
    svc = activate(lab)
    svc._schedule()
    job = svc._claim(2)
    assert job["status"] == "RUNNING"
    assert svc.overview()["reserved_calls"] == 1
    lab.now += HOUR
    svc = Service(lab.path, clock=lab.clock)
    tick = svc.tick()
    assert tick["unknown"] == 1 and tick["expired"] == 1 and not tick["jobs"]
    assert svc.detail(1)["job"]["calls"] is None
    assert svc._finish(job, {})["status"] == "UNKNOWN"
    assert svc.overview()["reserved_calls"] == 1


@pytest.mark.parametrize(
    "cap,reason", [({"monthly_budget_usd": "0.00015"}, "cost_limit"), ({"monthly_calls": 1}, "call_limit")]
)
def test_concurrent_workers_budget_and_month_rollover(lab, cap, reason):
    lab.config.update(cap)
    svc = activate(lab)

    def tick(_):
        return Service(lab.path, clock=lab.clock).tick(limit=1)["jobs"]

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [r for group in pool.map(tick, range(8)) for r in group]
    assert len(rows) == 2
    assert sorted(j["status"] for j in rows) == ["BLOCKED", "PASS"]
    assert svc.detail(2)["job"]["reason"] == reason
    assert svc.overview()["reserved_usd"] == "0.00015"
    lab.now += DAY
    assert all(r["status"] == "BLOCKED" for r in svc.tick()["jobs"])
    lab.now += 27 * DAY
    assert svc.overview()["month"] == "2027-02" and svc.overview()["reserved_calls"] == 0
    assert svc.tick()["jobs"][0]["status"] == "PASS"


def test_timeout_belongs_to_claiming_worker(lab):
    lab.now += 4 * HOUR
    svc = activate(lab)
    svc._schedule()
    job = svc._claim(2)
    lab.now += 3
    second = Service(lab.path, clock=lab.clock, timeout_sec=1)
    second.onboard(job["target"], expected_revision=2)
    assert second.tick()["unknown"] == 0
    assert svc.detail(job["id"])["job"]["status"] == "RUNNING"
    assert len(svc.history(status="QUEUED")["jobs"]) == 1


def test_initial_conflict_does_not_break_setup(lab):
    with pytest.raises(Conflict):
        lab.service.configure(lab.config, expected_revision=2)
    assert lab.service.settings()["revision"] == 0
    activate(lab)


def test_schedule_edits_cannot_double_the_day_or_week(lab):
    lab.config["targets"] = lab.config["targets"][:1]
    row = lab.config["targets"][0]
    row.update(daily_hours=[0, 1, 2], weekly_hour=3)
    svc = activate(lab)
    for i in range(4):
        lab.now = MONDAY + i * HOUR
        assert len(svc.tick()["jobs"]) == 1
    row.update(daily_hours=[4, 5, 6], weekday=1)
    svc.configure(lab.config, expected_revision=2)
    svc.set_enabled(True, expected_revision=3)
    expected = svc.overview()["next_slots"][0]
    assert expected["weekly"] == MONDAY + WEEK + DAY + 3 * HOUR
    assert expected["daily"] == MONDAY + DAY + 4 * HOUR
    for i in (4, 5, 6, 27):
        lab.now = MONDAY + i * HOUR
        assert svc.tick()["jobs"] == []


def test_history_uses_execution_order_instead_of_queue_order(lab):
    lab.config["targets"] = lab.config["targets"][:1]
    svc = activate(lab)
    lab.now += 4 * HOUR + 60
    svc.onboard("sample-chat", expected_revision=2)
    assert [r["id"] for r in svc.tick()["jobs"]] == [2, 1]
    lab.now += WEEK
    assert svc.tick()["jobs"][0]["quality"]["reference_jobs"] == [2, 1, 3]


def test_whole_month_matches_calendar_with_onboarding(lab):
    lab.now -= 3 * DAY
    svc = activate(lab)
    plan = svc.forecast("2027-01", include_onboarding=True)
    for t in lab.config["targets"]:
        svc.onboard(t["id"], expected_revision=2)
    for _ in range(31):
        for hr in (0, 4, 8, 16):
            lab.now += hr * HOUR
            results = svc.tick()["jobs"]
            assert all(item["status"] == "PASS" for item in results)
            lab.now -= hr * HOUR
        lab.now += DAY
    lab.now -= 1
    stats = svc.overview()
    assert stats["reserved_calls"] == plan["summary"]["total"]["calls"] == 371
    assert stats["reserved_usd"] == plan["summary"]["total"]["usd"] == "0.64685"
    assert stats["jobs_by_status"] == {"PASS": 196}


def test_mode_and_ledger_separation(lab):
    svc = activate(lab)
    with pytest.raises(Conflict):
        Service(lab.path, adapters={}).tick()
    assert not svc.history()["jobs"]
    foreign = lab.path.with_name("another.db")
    with closing(sqlite3.connect(foreign)) as conn:
        conn.execute("CREATE TABLE unrelated(n)")
    with pytest.raises(Conflict):
        Service(foreign).configure(lab.config, expected_revision=0)
    assert Service(foreign.with_name("empty.sqlite")).settings()["enabled"] is False
    with pytest.raises(ValueError):
        svc.configure({**lab.config, "api_key": "private"}, expected_revision=2)
    assert svc.settings()["revision"] == 2


def adapter_service(lab, send):
    row = lab.config["targets"][0]
    row["dubias_usd"] = None
    lab.config["targets"] = [row]
    adapters = {("vendor-a", row["id"], row["model"], row["api"]): SimpleNamespace(send=send)}
    lab.service = Service(lab.path, clock=lab.clock, adapters=adapters)
    return activate(lab)


def test_adapter_revocation_mid_run_and_origin_binding(lab):
    calls = []

    def send(request, *, max_tokens):
        calls.append(max_tokens)
        svc.set_enabled(False, expected_revision=2)
        return demo.transport(request)

    lab.now += 4 * HOUR
    svc = adapter_service(lab, send)
    job = svc.tick()["jobs"][0]
    assert calls == [2048]
    assert job["calls"] == 1 and job["reason"] == "dispatch_cancelled"
    assert job["status"] == "INCOMPLETE"
    assert not svc.settings()["enabled"]
    assert svc.overview()["spent_usd"] is None
    lab.config["targets"][0]["model"] = "different"
    with pytest.raises(ValueError):
        svc.configure(lab.config, expected_revision=3)


def test_weekly_quality_is_scoped_and_repeated(lab):
    week = 0

    def send(request, *, max_tokens):
        if request.scenario == "quality.json":
            if week >= 3 and request.turn <= 2:
                return core.Reply(200, "application/json", json.dumps(demo._text("chat", "wrong", False)))
            return quality.simulated(request)
        return demo.transport(request)

    svc = adapter_service(lab, send)
    lab.now += 4 * HOUR
    for week, expected in enumerate(["LEARNING"] * 3 + ["WATCH", "DROP"]):
        job = svc.tick()["jobs"][0]
        assert job["quality"]["status"] == expected
        lab.now += WEEK
    assert job["quality"]["correct"] == 6
    assert job["quality"]["reference_jobs"] == [1, 2, 3]
    assert "wrong" not in repr(svc.detail(5))


def test_weak_calibration_gaps_and_recovery(lab):
    def send(request, *, max_tokens):
        if request.scenario == "quality.json":
            if request.turn <= misses:
                return core.Reply(200, "application/json", json.dumps(demo._text("chat", "wrong", False)))
            return quality.simulated(request)
        return demo.transport(request)

    svc = adapter_service(lab, send)
    for week, misses, status in [
        (0, 4, "LEARNING"),
        (1, 0, "LEARNING"),
        (2, 0, "WEAK_REFERENCE"),
        (3, 0, "LEARNING"),
        (4, 2, "WATCH"),
        (6, 2, "WATCH"),
        (7, 2, "DROP"),
        (8, 0, "DROP"),
        (9, 0, "STABLE"),
    ]:
        lab.now = MONDAY + 4 * HOUR + week * WEEK
        q = svc.tick()["jobs"][0]["quality"]
        assert q["status"] == status
        if week >= 3:
            assert q["reference_jobs"] == [2, 3, 4]
        if week == 8:
            assert q["signal"] == "clear" and q["state"] == "quality_drop"


def test_incomplete_cannot_freeze_weak_reference(lab):
    def send(request, *, max_tokens):
        if request.scenario == "quality.json":
            if week == 2 and request.turn <= 4:
                return core.Reply(200, "application/json", json.dumps(demo._text("chat", "wrong", False)))
            if week == 3 and request.turn > 6:
                return core.Reply(429, "application/json", "{}")
            return quality.simulated(request)
        return demo.transport(request)

    svc = adapter_service(lab, send)
    for week in range(4):
        lab.now = MONDAY + 4 * HOUR + week * WEEK
        job = svc.tick()["jobs"][0]
    assert job["quality"]["status"] == "INCOMPLETE"
    assert len(job["quality"]["stable"]) == 4
    assert job["quality"]["reference_jobs"] == [1, 2, 3]


def test_only_explicit_worker_dispatches(lab):
    assert not lab.service.tick()["enabled"] and not lab.path.exists()
    svc = activate(lab)
    assert not svc.history()["jobs"]

    class Stop:
        waiting = False

        def is_set(self):
            return self.waiting

        def wait(self, seconds):
            assert seconds == 30
            self.waiting = True

    stop = Stop()
    svc.work_until(stop, batch_size=1)
    assert svc.overview()["reserved_calls"] == 2
    lab.now += 4 * HOUR
    svc.work_until(stop)
    assert svc.overview()["reserved_calls"] == 2


def test_missing_weekly_between_two_manual_requests(lab):
    def send(request, *, max_tokens):
        if request.scenario == "quality.json":
            if day >= 20 and request.turn <= 2:
                return core.Reply(200, "application/json", json.dumps(demo._text("chat", "wrong", False)))
            return quality.simulated(request)
        return demo.transport(request)

    svc = adapter_service(lab, send)
    for day in (0, 7, 14, 20, 22):
        lab.now = MONDAY + 4 * HOUR + day * DAY
        if day >= 20:
            svc.onboard("sample-chat", expected_revision=2)
        row = svc.tick()["jobs"][0]
        if day >= 20:
            assert row["quality"]["status"] == "WATCH"


def test_pause_during_credential_resolution(lab, monkeypatch):
    from kya import live
    from kya.service_adapter import ProviderAdapter

    def resolve():
        svc.set_enabled(False, expected_revision=2)
        return "fixture"

    monkeypatch.setattr(live, "_post", lambda *a, **kw: pytest.fail("request after pause"))
    lab.config["targets"] = lab.config["targets"][:1]
    route = ("vendor-a", "sample-chat", "sample-model", "chat")
    adapter = ProviderAdapter(target=route[1], model=route[2], api=route[3], key_source=resolve)
    lab.service = Service(lab.path, clock=lab.clock, adapters={route: adapter})
    svc = activate(lab)
    job = svc.tick()["jobs"][0]
    assert job["calls"] == 0 and job["reason"] == "dispatch_cancelled"
