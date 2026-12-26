"""Unit tests for Stage 1 Layer 4 (meter zero-mirror) and Layer 5 (service_checks details & transient threshold)."""

import json

import pytest

from kya import core, demo, meter, service_checks


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_meter_accepts_zero_mirror_fields_with_warning(api):
    if api == "chat":
        usage = {
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "total_tokens": 25,
            "input_tokens": 0,
            "output_tokens": 0,
        }
    else:
        usage = {
            "input_tokens": 20,
            "output_tokens": 5,
            "total_tokens": 25,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    row = meter.normalize(api, {"usage": usage}, 128)
    assert row["usage_status"] == "ok"
    assert row["input_tokens"] == 20 and row["output_tokens"] == 5
    assert row["usage_warning"] == "mirror_zero_usage"


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_meter_still_rejects_nonzero_mirror_conflicts(api):
    usage = {
        "prompt_tokens": 20,
        "completion_tokens": 5,
        "total_tokens": 25,
        "input_tokens": 19,
        "output_tokens": 6,
    }
    row = meter.normalize(api, {"usage": usage}, 128)
    assert row["usage_status"] == "invalid"
    assert "usage_warning" not in row


def _event(cases, api="chat", model="gpt-5.4"):
    from kya import cadence_run, fingerprint_flow, quality

    api_calls = sum(cadence_run._CASES[name].calls for name in cases)
    q_calls = len(quality.TASKS)
    return {
        "id": "job-1",
        "kind": "weekly",
        "target": "lab",
        "provider": "linkmodel",
        "api": api,
        "model": model,
        "at": "2026-12-25T10:00:00Z",
        "calls": api_calls + q_calls,
        "usd": "0.02",
        "steps": [
            {"kind": "api", "cases": list(cases), "runs": 1, "calls": api_calls, "usd": "0.01"},
            {"kind": "quality", "cases": ["quality.json"], "runs": 1, "calls": q_calls, "usd": "0.01"},
            {
                "kind": "dubias",
                "cases": [],
                "runs": 0,
                "samples_per_run": fingerprint_flow.SAMPLES,
                "calls": 0,
                "usd": "0",
            },
        ],
    }


def test_service_checks_transient_threshold_three_tolerates_glitches_and_stops_on_third():
    calls = []
    outcomes = iter(
        [
            core.Reply(503, "text/plain", b"busy"),
            core.Reply(200, "application/json", json.dumps(demo._text("chat", "KYA_OK", False)).encode()),
            core.Reply(503, "text/plain", b"busy"),
            OSError("timeout"),
            core.Reply(504, "text/plain", b"gw"),
        ]
    )

    class Adapter:
        detector = None

        def send(self, req, *, max_tokens):
            calls.append(req.scenario)
            item = next(outcomes)
            if isinstance(item, Exception):
                raise item
            return item

    ev = _event(["text.json", "no_tool.json", "usage.json", "limit.json", "reject_limit.json", "text.sse"])
    res = service_checks.execute(ev, Adapter(), max_transient_failures=3)
    rows = res["steps"][0]["rows"]
    assert rows[0]["status"] == "INCOMPLETE" and rows[0]["reason"] == "unavailable"
    assert rows[1]["status"] == "PASS"  # continued after 1st 503 and reset streak
    assert rows[2]["status"] == "INCOMPLETE"
    assert rows[3]["status"] == "INCOMPLETE" and rows[3]["reason"] == "transport_error"
    assert rows[4]["status"] == "INCOMPLETE" and rows[4]["reason"] == "unavailable"  # 3rd consecutive
    assert rows[5]["status"] == "SKIPPED" and rows[5]["calls"] == 0
    assert len(calls) == 5


def test_service_checks_still_stops_immediately_on_access_even_with_threshold_three():
    calls = []

    class Adapter:
        detector = None

        def send(self, req, *, max_tokens):
            calls.append(req.scenario)
            return core.Reply(401, "application/json", b'{"error":{"message":"bad key"}}')

    ev = _event(["text.json", "no_tool.json"])
    res = service_checks.execute(ev, Adapter(), max_transient_failures=3)
    assert len(calls) == 1
    assert res["steps"][0]["rows"][1]["status"] == "SKIPPED"


def test_service_checks_preserves_encrypted_mismatch_and_content_type_and_quality_format_warnings():
    part = {"type": "output_text", "text": "KYA_OK"}
    msg = {"type": "message", "id": "m", "role": "assistant", "content": [part]}
    frames = [
        {"type": "response.created", "response": {"id": "res", "status": "in_progress"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "r", "summary": []}},
        {"type": "response.output_item.done", "output_index": 0, "item": {"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "v1"}},
        {"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "m", "role": "assistant", "content": []}},
        {"type": "response.content_part.added", "output_index": 1, "content_index": 0, "item_id": "m", "part": {"type": "output_text", "text": ""}},
        {"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "item_id": "m", "delta": "KYA_OK"},
        {"type": "response.output_text.done", "output_index": 1, "content_index": 0, "item_id": "m", "text": "KYA_OK"},
        {"type": "response.content_part.done", "output_index": 1, "content_index": 0, "item_id": "m", "part": part},
        {"type": "response.output_item.done", "output_index": 1, "item": msg},
        {"type": "response.completed", "response": {"id": "res", "status": "completed", "output": [{"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "v2"}, msg]}},
    ]
    sse_body = "".join(f"data: {json.dumps(f)}\r\n\r\n" for f in frames)

    class Adapter:
        detector = None

        def send(self, req, *, max_tokens):
            if req.scenario == "text.sse":
                return core.Reply(200, "text/event-stream", sse_body)
            return core.Reply(200, "text/html", b"<html>oops</html>")

    ev = _event(["text.sse", "text.json"], api="responses", model="gpt-5.4-pro")
    res = service_checks.execute(ev, Adapter(), max_transient_failures=3)
    rows = res["steps"][0]["rows"]
    assert rows[0]["status"] == "PASS" and rows[0]["reasoning_encrypted_mismatch"] is True
    assert rows[1]["status"] == "FAIL" and rows[1]["content_type"]["actual"] == "text/html"


@pytest.mark.parametrize(
    "mime,payload,expected_reason",
    [
        (
            "application/json",
            json.dumps({"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "cut"}}]}).encode(),
            "truncated_max_tokens",
        ),
        ("text/html", b"<html>gateway error</html>", "wrong_content_type"),
    ],
)
def test_provider_adapter_propagates_dubias_unscored_reason_to_service_checks(
    monkeypatch, mime, payload, expected_reason
):
    from kya import cadence_run, fingerprint_flow, identity, live, quality
    from kya.service_adapter import ProviderAdapter

    class StubDetector:
        def supports(self, model):
            return True

        def bank_model(self, model):
            return model

        def challenges(self):
            return ["p1", "p2", "p3"]

        def analyze(self, samples, *, tag, model):
            raise AssertionError("should not score partial series")

    def fake_post(req, endpoint, key, cap, *, timing=None, timeout=90):
        if req.scenario == "fingerprint.json":
            return core.Reply(200, mime, payload)
        if req.scenario == "quality.json":
            return quality.simulated(req)
        return demo.transport(req)

    monkeypatch.setattr(live, "_post", fake_post)
    adapter = ProviderAdapter(
        target="lab",
        api="chat",
        model="gpt-5.4",
        key_source=lambda: "secret-key",
        detector=StubDetector(),
    )
    api_calls = cadence_run._CASES["text.json"].calls
    q_calls = len(quality.TASKS)
    fp_calls = identity.MIN_RUNS * fingerprint_flow.SAMPLES
    ev = {
        "id": "job-fp",
        "kind": "weekly",
        "target": "lab",
        "provider": "linkmodel",
        "api": "chat",
        "model": "gpt-5.4",
        "at": "2026-12-25T10:00:00Z",
        "calls": api_calls + q_calls + fp_calls,
        "usd": "0.03",
        "steps": [
            {"kind": "api", "cases": ["text.json"], "runs": 1, "calls": api_calls, "usd": "0.01"},
            {"kind": "quality", "cases": ["quality.json"], "runs": 1, "calls": q_calls, "usd": "0.01"},
            {
                "kind": "dubias",
                "cases": [],
                "runs": identity.MIN_RUNS,
                "samples_per_run": fingerprint_flow.SAMPLES,
                "calls": fp_calls,
                "usd": "0.01",
            },
        ],
    }
    res = service_checks.execute(ev, adapter, max_transient_failures=3)
    fp_step = res["steps"][2]
    assert fp_step["status"] == "INCOMPLETE"
    assert fp_step["series"][0]["unscored_reason"] == expected_reason
    # Backward-compatible 2-tuple return contract of ProviderAdapter.ask is preserved:
    assert adapter.ask(adapter.target, "p1", max_tokens=2048) == (200, "")
    assert adapter.last_unscored_reason == expected_reason
