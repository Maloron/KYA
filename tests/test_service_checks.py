"""Single-slot execution, in-memory transports only."""

import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import count

import pytest

from kya import (
    cadence,
    cadence_run,
    contract,
    core,
    demo,
    extended,
    fingerprint_flow,
    quality,
    service_checks,
)
from kya.fingerprint import DetectorError
from kya.service_checks import execute
from kya.stream import _events

PRIVATE = "private data https://private.invalid"


def event(kind="weekly", **changes):
    row = {
        "id": "test-route",
        "provider": "vendor",
        "model": "sample",
        "api": "chat",
        "cases": ["tool.json", "text.sse"],
        "daily_usd": "0.001",
        "api_usd": "0.01",
        "quality_usd": "0.004",
        "dubias_usd": "0.03",
        **changes,
    }
    config = {"targets": [row], "format": cadence.FORMAT}
    tasks = cadence_run.tasks(config, "2024-01-01", onboarding=kind == "onboarding")
    return next(t for t in tasks if t["kind"] == kind)


class Host:
    def __init__(self):
        self.detector = self
        self.sent = []
        self.asked = []
        self.runs = 0
        self.leaders = ["other"] * 3

    def send(self, request, *, max_tokens):
        self.sent.append((request.scenario, max_tokens))
        if request.scenario == "quality.json":
            return quality.simulated(request)
        return demo.transport(request)

    def supports(self, model):
        return model in ("sample", "other")

    def bank_model(self, model):
        if not self.supports(model):
            raise DetectorError(PRIVATE)
        return model

    def challenges(self):
        self.runs += 1
        return [f"{PRIVATE}-{self.runs}-{i}" for i in range(3)]

    def ask(self, target, prompt, *, max_tokens):
        self.asked.append((target.name, prompt, max_tokens))
        return 200, PRIVATE

    def analyze(self, outputs, *, tag, model):
        assert outputs == [PRIVATE] * 3
        top = self.leaders[self.runs - 1]
        return {
            "decision": "scored",
            "top": top,
            "rank": 1 if top == model else 2,
            "tag": tag,
            "model": model,
            "confidence": 0.9,
            "used": 3,
            "raw": PRIVATE,
        }


@pytest.mark.parametrize(
    "changes", [{"tag": "other-route"}, {"top": "invalid/a/b"}, {"model": "other-model"}]
)
def test_reject_foreign_evidence(monkeypatch, changes):
    host = Host()
    analyze = host.analyze
    monkeypatch.setattr(host, "analyze", lambda *a, **kw: {**analyze(*a, **kw), **changes})
    last = execute(event(), host)["steps"][-1]
    assert last["status"] == "INCOMPLETE" and not last["scored"] and not last["series"]


def test_builtin_detector_has_a_private_challenge_state():
    from kya.fingerprint import Detector

    class Local(Detector):
        def __init__(self):
            self._counts = None
            self._models = {"sample"}

        def challenges(self):
            self._counts = [292, 293, 294]
            return ["a", "b", "c"]

        def analyze(self, outputs, *, tag, model):
            assert self._counts == [292, 293, 294]
            return {
                "tag": tag,
                "model": model,
                "decision": "scored",
                "top": model,
                "rank": 1,
                "used": 3,
                "confidence": None,
            }

    host = Host()
    host.detector = Local()

    def other_route(*a, **kw):
        host.detector._counts = [301, 302, 303]
        return 200, "sample"

    host.ask = other_route
    last = execute(event(), host)["steps"][-1]
    assert last["status"] == "PASS" and last["ranking"] == "CLAIM_LEADS"
    assert execute(event(), Host())["steps"][-1]["ranking"] == "RECHECK_IDENTITY"


@pytest.mark.parametrize(
    "api,error",
    [
        ("chat", {"error": {"code": "insufficient_quota"}}),
        ("chat", {"error": {"code": "insufficient_quota", "message": "quota"}}),
        ("responses", {"error": {"code": "rate_limit_exceeded", "message": "quota"}}),
        ("messages", {"type": "error", "error": {"type": "rate_limit_error", "message": "quota"}}),
        ("gemini", {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}}),
    ],
)
@pytest.mark.parametrize("as_bytes", [True, False])
def test_json_quota_with_incorrect_stream_type(as_bytes, api, error):
    host = Host()
    body = "  " + json.dumps(error)
    host.send = lambda *a, **kw: core.Reply(200, "text/event-stream", body.encode() if as_bytes else body)
    result = execute(event(api=api, cases=["text.sse", "text.json"]), host)
    assert result["calls"] == 1 and result["reason"] == "quota"


def sanitized(result):
    body = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert PRIVATE not in body and "KYA_OK" not in body
    assert all(t.prompt not in body for t in quality.TASKS)
    assert result["calls"] == sum(s["calls"] for s in result["steps"])
    assert all(s["calls"] == len(s["timings"]) for s in result["steps"])


@pytest.mark.parametrize("api", contract.APIS)
def test_offline_full_suite_and_three_synthetic_series_without_identity(monkeypatch, api):
    monkeypatch.setattr(fingerprint_flow, "Detector", lambda *a: pytest.fail("SDK touched"))
    plan = event("onboarding", api=api, cases=[c.name for c in extended.profile("extended")])
    original = deepcopy(plan)
    result = execute(plan)
    assert plan == original
    assert result["mode"] == "simulation" and result["status"] == "PASS"
    assert result["calls"] == plan["calls"]
    checks, batch, fp = result["steps"]
    assert [r["scenario"] for r in checks["rows"]] == plan["steps"][0]["cases"]
    assert batch["score"]["correct"] == len(quality.TASKS)
    assert fp["scored"] == len(fp["series"]) == 3 and fp["calls"] == 9
    assert {s["decision"] for s in fp["series"]} == {"simulated"}
    assert fp["leader"] is None and fp["identity"] == "NOT_EVALUATED"
    sanitized(result)


@pytest.mark.parametrize("scenario", ["tool.sse", "parallel.sse"])
@pytest.mark.parametrize(
    "opening,format_seen,status",
    [(', "input": {}', "object", "PASS"), ("", "missing", "PASS"), (', "input": null', "invalid", "FAIL")],
)
def test_messages_tool_input_format_preserves_outcome(scenario, opening, format_seen, status):
    class Peer(Host):
        def send(self, request, *, max_tokens):
            reply = super().send(request, max_tokens=max_tokens)
            if request.scenario == scenario and request.turn == 1:
                body = reply.body.replace(', "input": {}', opening)
                return core.Reply(reply.status, reply.content_type, body)
            return reply

    result = execute(event(api="messages", cases=[scenario, "text.json"]), Peer())
    tool, text = result["steps"][0]["rows"]
    assert tool["tool_input_format"] == format_seen
    assert tool["status"] == result["status"] == status
    if status == "PASS":
        assert tool["calls"] == 2
    assert text["status"] == "PASS" and "tool_input_format" not in text
    sanitized(result)


@pytest.mark.parametrize("scenario", ["tool.sse", "parallel.sse", "refs.sse"])
def test_missing_tool_input_does_not_mask_terminal_quota(scenario):
    class Peer(Host):
        def send(self, request, *, max_tokens):
            reply = super().send(request, max_tokens=max_tokens)
            if request.scenario != scenario or request.turn != 1:
                return reply
            frames = list(_events(reply.body))[:-2]
            for frame in frames:
                frame.get("content_block", {}).pop("input", None)
            frames.append({"type": "error", "error": {"type": "rate_limit_error", "message": PRIVATE}})
            return core.Reply(200, reply.content_type, demo._sse("messages", frames)["sse"])

    result = execute(event(api="messages", cases=[scenario, "text.json"]), Peer())
    assert result["calls"] == 1 and result["reason"] == "quota"
    tool, text = result["steps"][0]["rows"]
    assert tool["tool_input_format"] == "missing" and text["status"] == "SKIPPED"
    sanitized(result)


def test_daily_reports_monotonic_time_and_optional_ttft(monkeypatch):
    @dataclass(frozen=True)
    class Timed(core.Reply):
        ttft_ms: float = 1.5
        private: str = PRIVATE

    def send(request, *, max_tokens):
        assert max_tokens == 256
        reply = demo.transport(request)
        return Timed(reply.status, reply.content_type, reply.body)

    host = Host()
    host.send = send
    monkeypatch.setattr(service_checks, "perf_counter_ns", count(0, 2_000_000).__next__)
    result = execute(event("daily"), host)
    assert result["calls"] == 1 and result["status"] == "PASS"
    assert result["steps"][0]["timings"] == [{"elapsed_ms": 2, "ttft_ms": 1.5}]
    assert result["elapsed_ms"] >= result["steps"][0]["elapsed_ms"] >= 2
    sanitized(result)


def test_adapter_uses_caps_unique_challenges_and_only_saves_validated_leaders():
    host = Host()
    plan = event(api_max_tokens=333, dubias_max_tokens=555)
    result = execute(plan, host)
    assert result["mode"] == "adapter" and result["status"] == "PASS"
    assert result["calls"] == plan["calls"] == len(host.sent) + len(host.asked)
    assert [cap for _, cap in host.sent] == [333] * 3 + [256] * len(quality.TASKS)
    assert len(set(host.asked)) == 9
    assert {(target, cap) for target, _, cap in host.asked} == {("test-route", 555)}
    fp = result["steps"][-1]
    assert fp["leader"] == "other" and fp["scored"] == 3 and fp["identity"] == "NOT_EVALUATED"
    assert all(s["rank"] == 2 for s in fp["series"])
    sanitized(result)


def test_mixed_leaders_are_not_collapsed_to_one():
    host = Host()
    host.leaders[1] = "sample"
    fp = execute(event(), host)["steps"][-1]
    assert fp["scored"] == 3 and fp["leader"] is None
    assert [s["leader"] for s in fp["series"]] == host.leaders


@pytest.mark.parametrize("price,overall", [(None, "PASS"), ("0.01", "INCOMPLETE")])
def test_unsupported_bank_never_spends_the_reservation(price, overall):
    host = Host()
    result = execute(event(model="unavailable", dubias_usd=price), host)
    fp = result["steps"][-1]
    assert result["status"] == overall and fp["status"] == "NO_COVERAGE"
    assert fp["calls"] == 0 and not host.runs and not host.asked


@pytest.mark.parametrize("code", [401, 402, 403, 407, 429, 503, 0])
def test_stop_after_first_unavailable_exchange_even_if_transport_raises(code):
    host = Host()

    def send(request, *, max_tokens):
        host.sent.append(request.turn)
        if not code:
            raise OSError(PRIVATE)
        return core.Reply(code, PRIVATE, PRIVATE)

    host.send = send
    result = execute(event(), host)
    assert result["calls"] == len(host.sent) == 1 and not host.asked
    assert [s["status"] for s in result["steps"]] == ["INCOMPLETE", "SKIPPED", "SKIPPED"]
    assert result["steps"][0]["rows"][1]["calls"] == 0
    assert result["status"] == "INCOMPLETE"
    sanitized(result)


@pytest.mark.parametrize(
    "scenario,status", [("text.json", 200), ("text.sse", 200), ("reject_limit.json", 400)]
)
def test_stop_on_structured_quota_even_for_sse_or_expected_rejections(scenario, status):
    host = Host()

    def send(request, *, max_tokens):
        body = json.dumps({"error": {"code": "insufficient_quota", "message": PRIVATE}})
        if request.stream:
            return core.Reply(status, "text/event-stream", "data: " + body + "\n\n")
        return core.Reply(status, "application/json", body)

    host.send = send
    result = execute(event(cases=[scenario, "tool.json"]), host)
    assert result["calls"] == 1 and result["status"] == "INCOMPLETE"
    assert result["steps"][0]["rows"][0]["reason"] == "quota"
    sanitized(result)


@pytest.mark.parametrize("scenario", ["text.sse", "reject_limit.json"])
def test_json_authentication_error_wins_over_wrong_mime_or_rejection(scenario):
    host = Host()

    def send(request, *, max_tokens):
        body = json.dumps({"error": {"code": "invalid_api_key", "message": PRIVATE}})
        return core.Reply(200, "application/json", body)

    host.send = send
    result = execute(event(cases=[scenario, "tool.json"]), host)
    assert result["calls"] == 1 and result["status"] == "INCOMPLETE" and result["reason"] == "access"
    sanitized(result)


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("scenario", ["reject_limit.json", "text.json"])
def test_server_error_in_rejection_stops_subsequent_scenarios_and_steps(scenario, status):
    host = Host()

    def send(request, *, max_tokens):
        body = json.dumps({"error": {"code": "server_error", "message": PRIVATE}})
        return core.Reply(status, "application/json", body)

    host.send = send
    result = execute(event(cases=[scenario, "tool.json"]), host)
    assert result["status"] == "INCOMPLETE" and result["reason"] == "unavailable"
    assert result["calls"] == 1 and not host.asked
    assert [s["status"] for s in result["steps"]] == ["INCOMPLETE", "SKIPPED", "SKIPPED"]
    sanitized(result)


@pytest.mark.parametrize("phase", ["api", "quality", "dubias"])
def test_dispatch_cancelled_before_the_exchange_does_not_count_as_a_call(phase):
    host = Host()
    peer = host.send

    def send(request, *, max_tokens):
        if request.turn == 2 and phase == ("quality" if request.scenario == "quality.json" else "api"):
            raise service_checks.DispatchCancelled
        return peer(request, max_tokens=max_tokens)

    def ask(*args, **kwargs):
        raise service_checks.DispatchCancelled

    host.send, host.ask = send, ask
    result = execute(event(), host)
    assert result["reason"] == "dispatch_cancelled" and result["status"] == "INCOMPLETE"
    assert (
        result["calls"]
        == len(host.sent)
        == {"api": 1, "quality": 4, "dubias": 3 + len(quality.TASKS)}[phase]
    )
    sanitized(result)


@pytest.mark.parametrize("partial", [False, True])
def test_wrong_quality_answer_is_graded_separately_from_failed_exchanges(partial):
    host = Host()
    peer = host.send

    def send(request, *, max_tokens):
        if request.scenario == "quality.json" and request.turn == 2:
            if partial:
                return core.Reply(429, PRIVATE, PRIVATE)
            return core.Reply(200, "application/json", json.dumps(demo._text("chat", PRIVATE, False)))
        return peer(request, max_tokens=max_tokens)

    host.send = send
    result = execute(event(), host)
    api, batch, fp = result["steps"]
    assert batch["score"]["complete"] is not partial
    if partial:
        assert batch["score"]["graded"] == 1 and batch["score"]["accuracy_pct"] is None
        assert result["calls"] == api["calls"] + 2 and fp["status"] == "SKIPPED"
    else:
        assert batch["score"]["correct"] == len(quality.TASKS) - 1
        assert result["status"] == "PASS" and fp["calls"] == 9
    sanitized(result)


def test_early_api_contract_failure_does_not_spend_unused_turns():
    host = Host()
    peer = host.send

    def send(request, *, max_tokens):
        if request.scenario == "tool.json":
            return core.Reply(200, "application/json", PRIVATE)
        return peer(request, max_tokens=max_tokens)

    host.send = send
    plan = event()
    result = execute(plan, host)
    assert result["status"] == "FAIL" and result["calls"] == plan["calls"] - 1
    assert [s["status"] for s in result["steps"]] == ["FAIL", "PASS", "PASS"]
    sanitized(result)


@pytest.mark.parametrize(
    "error,calls", [("quota", 4), ("exception", 4), ("bad_leader", 6), ("detector", 6)]
)
def test_partial_fingerprints_preserve_prior_counts_without_leaking_samples(error, calls):
    host = Host()
    peer = host.ask

    def ask(target, prompt, *, max_tokens):
        answer = peer(target, prompt, max_tokens=max_tokens)
        if host.runs == 2:
            if error == "quota":
                return 429, PRIVATE
            if error == "exception":
                raise OSError(PRIVATE)
            if error == "bad_leader":
                host.leaders[1] = PRIVATE
            if error == "detector":
                host.analyze = broken
        return answer

    def broken(*args, **kwargs):
        raise DetectorError(PRIVATE)

    host.ask = ask
    result = execute(event(), host)
    fp = result["steps"][-1]
    assert result["status"] == fp["status"] == "INCOMPLETE"
    assert fp["scored"] == 1 and fp["leader"] is None
    assert fp["calls"] == len(host.asked) == calls
    sanitized(result)


@pytest.mark.parametrize(
    "fault", ["total", "cost", "calls", "samples_per_run", "runs", "max_tokens", "cases"]
)
def test_invalid_last_step_or_total_is_rejected_before_any_dispatch(fault):
    host = Host()
    plan = event()
    if fault == "total":
        plan["calls"] -= 1
    elif fault == "cost":
        plan["usd"] = "0"
    else:
        plan["steps"][-1][fault] = [PRIVATE] if fault == "cases" else 0
    result = execute(plan, host)
    assert result["status"] == "INCOMPLETE" and result["reason"] == "invalid_plan"
    assert not result["calls"] and not host.asked and not host.sent
    sanitized(result)
