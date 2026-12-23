"""Exercise the actual scheduler and bank comparisons with a socket-free synthetic upstream."""

import json
import socket
from datetime import datetime, timedelta, timezone
from itertools import count
from types import SimpleNamespace

import pytest
from test_bank import group
from test_catalog import entry, read
from test_service import HOUR, MONDAY, WEEK
from test_service_http import _request

from kya import bank, baseline, cadence, core, demo, live, quality
from kya.service import Service
from kya.service_adapter import ProviderAdapter
from kya.service_trust import ReferenceBank


class Detector:
    built_at = "2020-01-01T00:00:00Z"
    bank_sha256 = "e" * 64
    top = "other"

    def supports(self, model):
        return True

    def bank_model(self, model):
        return model

    def challenges(self):
        return ["probe-a", "probe-b", "probe-c"]

    def analyze(self, answers, *, tag, model):
        assert answers == ["private sample"] * 3
        top = self.top if isinstance(self.top, str) else next(self.top)
        return {
            "tag": tag,
            "model": model,
            "decision": "scored",
            "used": 3,
            "top": top,
            "confidence": None,
            "rank": 1 if model == top else 2,
        }


def controls(api="chat", *, split=False):
    data = bank.build(reports=group(1, tag=None, top=None if split else "model-a", api=api))
    fp = bank.build(reports=group(8, tag=None, api_tests=False, top="model-a", api=api)) if split else None
    return data, fp


@pytest.fixture
def lab(tmp_path, monkeypatch):
    state = SimpleNamespace(
        now=MONDAY + 4 * HOUR,
        path=tmp_path / "jobs.db",
        detector=Detector(),
        wrong=True,
        missed=0,
        hint=None,
        fail=None,
        calls=[],
        flags=[],
    )

    def post(req, endpoint, key, cap, *, timing=None, timeout):
        name = req.scenario
        state.calls.append(name)
        if timing:
            state.flags.append((name, timing.include_usage))
        if state.fail == name:
            return core.Reply(429, "application/json", "{}")
        if name == "fingerprint.json":
            reply = core.Reply(
                200, "application/json", json.dumps(demo._text(req.target.api, "private sample", False))
            )
        elif (name == "text.json" and state.wrong) or (name == "quality.json" and req.turn <= state.missed):
            reply = core.Reply(
                200, "application/json", json.dumps(demo._text(req.target.api, "wrong", False))
            )
        elif name == "quality.json":
            reply = quality.simulated(req)
        else:
            reply = demo.transport(req)
        if endpoint.observations is not None and reply.status == 200:
            headers = {"x-ms-region": "west", "apim-request-id": "hidden"} if name == state.hint else {}
            kind = "fingerprint" if name == "fingerprint.json" else "api"
            body = reply.body if isinstance(reply.body, bytes) else reply.body.encode()
            endpoint.observations[kind].observe(headers, body)
        return reply

    # Wall-clock stamps must be unique even on low-resolution clocks.
    original = baseline.stamp
    stamps = count()
    start = datetime.now(timezone.utc) - timedelta(minutes=1)

    def stamp(tag, endpoint):
        return dict(original(tag, endpoint), at=(start + timedelta(milliseconds=next(stamps))).isoformat())

    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("unexpected network"))
    monkeypatch.setattr(live, "_post", post)
    monkeypatch.setattr(baseline, "stamp", stamp)
    return state


def setup(
    lab,
    *,
    api="chat",
    refs=True,
    base="https://private.invalid/v1",
    model="model-a",
    platform=None,
    auth="native",
    verified=(),
    fp=True,
    cases=None,
    sim=False,
    **comparison,
):
    if refs is True:
        refs = ReferenceBank(controls(api)[0])
    target = {
        "id": "sample",
        "api": api,
        "model": model,
        "provider": "vendor",
        "cases": cases or ["text.json"],
        "daily_usd": "0.001",
        "api_usd": "0.01",
        "quality_usd": "0.02",
        "dubias_usd": "0.03" if fp else None,
        "api_max_tokens": 128,
    }
    if fp:
        target["dubias_max_tokens"] = 128
    lab.adapter = ProviderAdapter(
        target="sample",
        api=api,
        model=model,
        base_url=base,
        key_source=lambda: "private-value",
        detector=lab.detector,
        auth=auth,
        platform=platform,
        verified_controls=verified,
        **comparison,
    )
    lab.bindings = {("vendor", "sample", model, api): lab.adapter}
    service = Service(
        lab.path, adapters=None if sim else lab.bindings, references=refs, clock=lambda: lab.now
    )
    if not lab.path.exists():
        service.configure({"format": cadence.FORMAT, "targets": [target]}, expected_revision=0)
        service.set_enabled(True, expected_revision=1)
    return service


def run(service):
    (job,) = service.tick()["jobs"]
    return service.detail(job["id"])["job"]


@pytest.mark.parametrize("api", ["chat", "responses", "messages", "gemini"])
@pytest.mark.parametrize("split", [False, True])
def test_scheduled_substitution(lab, api, split):
    data, fp = controls(api, split=split)
    refs = ReferenceBank(data, fp_bank=fp)
    data.clear()
    svc = setup(lab, api=api, refs=refs)
    job = run(svc)
    assessment = job["result"]["trust"]
    assert job["verdict"] == assessment["status"] == "SUSPECTED_SUBSTITUTION", assessment
    assert assessment["api_checks"]["identity_evidence"] == ["text.json"]
    assert assessment["schedule_checked"]
    assert assessment["fingerprint"]["alternatives"] == {"other": 3}
    assert assessment["bank_id"] == refs.snapshot
    assert job["status"] == "FAIL" and job["calls"] == len(lab.calls) == 18
    assert job["reserved_usd"] == "0.12" and svc.overview()["reserved_calls"] == 18
    assert not svc.tick()["jobs"] and len(lab.calls) == 18
    assert lab.adapter._endpoint.observations is None
    assert "_binding" not in json.dumps(job)
    for secret in (
        "private.invalid",
        "private-value",
        "private sample",
        "probe-a",
        "route_hash",
        "e" * 64,
    ):
        assert secret not in json.dumps(job)
        assert secret.encode() not in lab.path.read_bytes()
    reader = Service(lab.path, adapters={})
    assert _request(reader, "jobs/1") == (200, {"job": job, "mode": "adapter"})
    status, page = _request(reader, "jobs?verdict=SUSPECTED_SUBSTITUTION")
    assert status == 200 and page["jobs"][0]["verdict"] == job["verdict"]
    assert _request(reader, "jobs?verdict=API_DIFF")[1]["jobs"] == []
    assert _request(reader, "jobs?verdict=PASS")[0] == 400
    assert "private" not in json.dumps(page)


def test_latched_drop_does_not_confirm_a_new_substitution(lab):
    lab.wrong = False
    lab.detector.top = "model-a"
    svc = setup(lab)
    for i, expected in enumerate(
        ["INCONCLUSIVE"] * 3
        + ["CONSISTENT", "RECHECK_IDENTITY", "SUSPECTED_SUBSTITUTION", "RECHECK_IDENTITY"]
    ):
        if i >= 4:
            lab.detector.top = "other"
            lab.missed = 2 if i in (4, 5) else 0
        job = run(svc)
        assert job["verdict"] == expected, job["result"]["trust"]
        assert job["status"] == "PASS"
        if i == 5:
            assert job["quality"]["confirmation"] == "repeated_tasks"
        lab.now += WEEK
    assert job["quality"]["status"] == "DROP"
    assert job["result"]["trust"]["quality"]["status"] == "WATCH"
    assert svc.history(status="PASS", verdict="SUSPECTED_SUBSTITUTION")["jobs"][0]["id"] == 6


def test_bedrock_requires_matching_controls_and_stable_quality(lab):
    def with_bedrock(data, start, api_tests):
        docs = group(
            start,
            tag="cloud",
            api="messages",
            platform="bedrock",
            api_tests=api_tests,
            top=None if api_tests else "model-a",
        )
        for doc in docs:
            doc["run"]["auth_mode"] = "bearer"
        return bank.build(reports=docs, gateway_control=True, upstream_api="messages", extend=data)

    api, fp = controls("messages", split=True)
    refs = ReferenceBank(with_bedrock(api, 11, True), fp_bank=with_bedrock(fp, 14, False))
    svc = setup(lab, api="messages", platform="bedrock", auth="bearer", refs=refs)
    lab.wrong = False
    lab.detector.top = "model-a"
    for expected in ["INCONCLUSIVE"] * 3 + ["CONSISTENT"]:
        result = run(svc)["result"]["trust"]
        assert result["status"] == expected
        assert result["controls"] == {"bedrock": "MATCH"}
        assert result["aligned"] == ["bedrock"]
        lab.now += WEEK
    lab.detector.top = "other"
    lab.wrong = True
    result = run(svc)["result"]["trust"]
    assert result["status"] == "API_DIFF"
    assert result["fingerprint"]["verdict"] == "AMBIGUOUS"
    assert result["fingerprint"]["controls"] == {"bedrock": "AMBIGUOUS"}


def test_onboarding_and_daily(lab):
    lab.now += HOUR
    svc = setup(lab)
    svc.onboard("sample", expected_revision=2)
    assert run(svc)["verdict"] == "SUSPECTED_SUBSTITUTION"
    lab.now += 3 * HOUR
    daily = run(svc)
    assert daily["calls"] == 1 and daily["verdict"] is None
    assert "trust" not in daily["result"] and lab.flags[-1] == ("text.sse", True)


@pytest.mark.parametrize(
    "variant",
    [
        "no_bank",
        "no_reference",
        "simulation",
        "no_platform_control",
        "direct_endpoint",
        "incomplete_fingerprint",
        "incomplete_checks",
        "quality_platform_conflict",
        "invalid_evidence",
    ],
)
def test_missing_or_interrupted_evidence(lab, variant):
    opts = {}
    if variant == "no_bank":
        opts.update(refs=None)
    if variant == "no_reference":
        opts.update(refs=ReferenceBank(controls("gemini")[0]))
    if variant == "simulation":
        opts.update(sim=True)
    if variant == "no_platform_control":
        opts.update(api="messages", platform="bedrock")
        lab.detector.top = "model-a"
    if variant == "direct_endpoint":
        opts.update(base=None)
    if variant == "incomplete_fingerprint":
        lab.fail = "fingerprint.json"
    if variant == "incomplete_checks":
        lab.fail = "quality.json"
    if variant == "quality_platform_conflict":
        lab.hint = "quality.json"
    if variant == "invalid_evidence":
        lab.detector.bank_sha256 = None
    job = run(setup(lab, **opts))
    assert job["verdict"] == ("NOT_EVALUATED" if opts.get("sim") else "INCONCLUSIVE")
    assert job["result"]["trust"]["reason"] == variant
    if lab.fail:
        assert lab.calls.count(lab.fail) == 1


@pytest.mark.parametrize("case", ["stale", "sha", "cap", "mixed", "azure_hint", "azure", "no_fp", "auth"])
def test_non_comparable_evidence(lab, case):
    opts = {}
    data, fp = controls("messages" if case == "auth" else "chat", split=True)
    entry = fp["entries"][0]
    if case == "stale":
        entry["runs"][0]["at"] = "2020-01-02T00:00:00Z"
    if case == "sha":
        entry["fingerprint"]["bank_sha256"] = "7" * 64
    if case == "cap":
        entry["fingerprint"]["max_tokens"] = 129
    if case == "mixed":
        lab.detector.top = iter(["model-a", "other", "other"])
    if case == "azure_hint":
        lab.hint = "fingerprint.json"
    if case == "azure":
        opts.update(platform="azure")
    if case == "no_fp":
        opts.update(fp=False)
    if case == "auth":
        opts.update(api="messages", auth="bearer")
    refs = ReferenceBank(data, fp_bank=fp)
    result = run(setup(lab, refs=refs, **opts))["result"]["trust"]
    assert result["status"] not in ("CONSISTENT", "SUSPECTED_SUBSTITUTION")
    if case == "no_fp":
        assert result["status"] == "API_DIFF" and len(lab.calls) == 9
    if case == "azure_hint":
        assert result["hosting_hint"] == "azure_possible"


@pytest.mark.parametrize("verified", [False, True])
def test_gateway_needs_specific_control_verification(lab, verified):
    data = bank.build(
        reports=group(1, tag="control", platform="openai", top="model-a"), gateway_control=True
    )
    setup(lab)
    entry = data["entries"][0]
    entry["route_hash"] = baseline.stamp("sample", lab.adapter._endpoint)["route_hash"]
    svc = setup(lab, refs=ReferenceBank(data), verified=["control"] if verified else ["unrelated"])
    job = run(svc)
    assert (job["verdict"] == "SUSPECTED_SUBSTITUTION") is verified
    if not verified:
        assert job["result"]["trust"]["controls"] == {"openai": "VERIFY_ROUTES"}


def test_binding_change_cannot_carry_quality_control(lab):
    svc = setup(lab)
    lab.wrong = False
    for _ in range(4):
        run(svc)
        lab.now += WEEK
    lab.missed = 2
    assert run(svc)["quality"]["status"] == "WATCH"
    lab.now += WEEK
    job = run(setup(lab, base="https://new.invalid/v1"))
    assert job["quality"]["reference_jobs"] == [job["id"]]
    assert job["verdict"] == "RECHECK_IDENTITY"


def test_invalid_control_rejected_before_use():
    data, fp = controls(split=True)
    with pytest.raises(ValueError):
        ReferenceBank(data, fp_bank=data)
    with pytest.raises(ValueError):
        ReferenceBank(data, max_age_days=0)
    fp["entries"][0]["runs"][0]["id"] = data["entries"][0]["runs"][0]["id"]
    with pytest.raises(ValueError):
        ReferenceBank(data, fp_bank=fp)
    with pytest.raises(ValueError):
        ReferenceBank({"format": bank.FORMAT, "entries": []})


@pytest.mark.parametrize("phase", ["text.json", "quality.json", "fingerprint.json"])
def test_rejected_cloud_evidence_cannot_prime_or_confirm_quality(lab, phase):
    lab.wrong = False
    lab.hint = phase
    service = setup(lab, platform="openai")
    assert run(service)["quality"]["reference_jobs"] == []
    lab.hint = None
    for _ in range(3):
        lab.now += WEEK
        run(service)
    lab.hint = phase
    lab.missed = 2
    lab.now += WEEK
    rejected = run(service)
    assert rejected["verdict"] == "INCONCLUSIVE"
    assert rejected["quality"]["signal"] == "incomplete"
    lab.now += WEEK
    lab.hint = None
    current = run(service)
    assert current["quality"]["reference_jobs"] == [2, 3, 4]
    assert current["quality"]["confirmation"] is None
    assert current["verdict"] == "RECHECK_IDENTITY"


def test_credential_rotation_during_capture_stops_before_next_send(lab):
    service = setup(lab)
    keys = iter(["first"] * 9 + ["second"] * 9)
    lab.adapter._resolve = lambda: next(keys)
    job = run(service)
    assert job["calls"] == len(lab.calls) == 9
    assert job["verdict"] == "INCONCLUSIVE"
    assert job["reason"] == "dispatch_cancelled"
    assert job["quality"]["signal"] == "incomplete"
    assert job["quality"]["reference_jobs"] == []
    assert "fingerprint.json" not in lab.calls
    assert job["reserved_usd"] == "0.12"


@pytest.mark.parametrize("api", ["chat", "messages"])
def test_actual_profile_and_fixed_reasoning_limits(lab, api):
    chat = api == "chat"
    scenario = "text.sse" if chat else "reasoning.json"
    tags = group(1, tag="source", platform="openai" if chat else "anthropic", api=api, top="model-a")
    data = bank.build(reports=tags, gateway_control=True)
    control = data["entries"][0]
    if not chat:
        control["auth_mode"] = control["fingerprint"]["auth_mode"] = "native"
    control["scenarios"][scenario] = {
        "confirmed": True,
        "counts": {"PASS": 3},
        "settings": {"limit": 128, "profile": "litellm"} if chat else {"limit": 2048, "mode": "adaptive"},
    }
    catalog = read(
        entry(
            id="model-a",
            api=api,
            check=["text", "stream", "reasoning"],
            mode="effort" if chat else "adaptive",
        )
    )
    lab.wrong = False
    lab.detector.top = "model-a"
    svc = setup(
        lab,
        api=api,
        refs=ReferenceBank(data),
        cases=["text.json", scenario],
        comparison_profile="litellm" if chat else "strict",
        comparison_catalog=catalog,
    )
    report = run(svc)["result"]["trust"]
    assert report["api_checks"]["status"] == "MATCH", report
    assert report["aligned"] == [control["platform"]]
    if chat:
        assert ("text.sse", False) in lab.flags


def test_catalog_skip_is_not_silently_removed(lab):
    svc = setup(lab, cases=["text.json", "tool.json"], comparison_catalog=read(entry(id="model-a")))
    job = run(svc)
    assert job["verdict"] is None and job["status"] == "BLOCKED"
    assert job["reserved_usd"] == "0" and svc.overview()["reserved_calls"] == 0
    assert job["reason"] == "invalid_plan" and lab.calls == []
    lab.now += 4 * HOUR
    assert run(svc)["status"] == "PASS"
    assert svc.overview()["reserved_calls"] == 1


def test_stale_fp_bank_has_a_specific_reason(lab):
    lab.wrong = False
    lab.detector.top = "model-a"
    api, fp = controls(split=True)
    fp["entries"][0]["runs"][0]["at"] = "2021-01-02T00:00:00Z"
    job = run(setup(lab, refs=ReferenceBank(api, fp_bank=fp)))
    assert job["verdict"] == "INCONCLUSIVE"
    assert job["result"]["trust"]["reason"] == "stale_control"


def test_cancelled_job_cannot_confirm_another_account(lab):
    svc = setup(lab)
    lab.wrong = False
    for _ in range(3):
        run(svc)
        lab.now += WEEK
    lab.missed = 2
    keys = iter(["first"] * 9 + ["second"])
    lab.adapter._resolve = lambda: next(keys, "second")
    assert run(svc)["quality"]["signal"] == "incomplete"
    lab.now += WEEK
    current = run(svc)
    assert current["quality"]["confirmation"] is None
    assert current["verdict"] == "RECHECK_IDENTITY"


def test_api_only_bank_accumulates_no_false_identity_assurance(lab):
    lab.wrong = False
    lab.detector.top = "model-a"
    api_only, _ = controls(split=True)
    svc = setup(lab, refs=ReferenceBank(api_only))
    for _ in range(4):
        job = run(svc)
        lab.now += WEEK
    assert job["quality"]["status"] == "STABLE"
    assert job["verdict"] == "INCONCLUSIVE"
    assert job["result"]["trust"]["reason"] == "no_fingerprint_control"
    assert job["result"]["trust"]["api_checks"]["status"] == "MATCH"
