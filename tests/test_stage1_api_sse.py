"""Unit tests for Stage 1 Layer 1 rules (Responses encrypted_content, Chat tool reasoning, live transient stop)."""

import json

import pytest

from kya import core, live
from kya.native_stream import assemble_native
from kya.stream import assemble

MIME = "text/event-stream; charset=utf-8"
ARGS = {"order_id": "T-42", "options": {"delivery": "pickup"}}


def _sse(frames):
    return "".join(f"data: {json.dumps(frame)}\r\n\r\n" for frame in frames)


def test_responses_encrypted_content_mismatch_passes_with_warning():
    part = {"type": "output_text", "text": "KYA_OK"}
    msg = {"type": "message", "id": "m", "role": "assistant", "content": [part]}
    reasoning_done = {"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "enc_v1"}
    reasoning_final = {"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "enc_v2"}
    frames = [
        {"type": "response.created", "response": {"id": "res", "status": "in_progress"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "r", "summary": []}},
        {"type": "response.output_item.done", "output_index": 0, "item": reasoning_done},
        {"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "m", "role": "assistant", "content": []}},
        {"type": "response.content_part.added", "output_index": 1, "content_index": 0, "item_id": "m", "part": {"type": "output_text", "text": ""}},
        {"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "item_id": "m", "delta": "KYA_OK"},
        {"type": "response.output_text.done", "output_index": 1, "content_index": 0, "item_id": "m", "text": "KYA_OK"},
        {"type": "response.content_part.done", "output_index": 1, "content_index": 0, "item_id": "m", "part": part},
        {"type": "response.output_item.done", "output_index": 1, "item": msg},
        {"type": "response.completed", "response": {"id": "res", "status": "completed", "output": [reasoning_final, msg]}},
    ]
    report = {}
    reply = assemble_native("responses", MIME, _sse(frames), report=report)
    assert reply["output"][1]["content"][0]["text"] == "KYA_OK"
    assert report["reasoning_encrypted_mismatch"] is True

    # End-to-end through core.run_suite: status is PASS with warning flag set on the row.
    target = core.Target("candidate", "responses", "gpt-5.4-pro")
    body = _sse(frames)
    suite = core.run_suite(
        [target],
        {"candidate": lambda req: core.Reply(200, MIME, body)},
        max_calls=1,
        scenarios=[c for c in core.DEFAULTS if c.name == "text.sse"],
    )
    row = suite["rows"][0]
    assert row["status"] == "PASS"
    assert row["reasoning_encrypted_mismatch"] is True


def test_responses_non_encrypted_reasoning_or_message_mismatch_still_fails():
    part = {"type": "output_text", "text": "KYA_OK"}
    msg = {"type": "message", "id": "m", "role": "assistant", "content": [part]}
    reasoning_done = {"type": "reasoning", "id": "r", "summary": [{"type": "summary_text", "text": "a"}]}
    reasoning_final = {"type": "reasoning", "id": "r", "summary": [{"type": "summary_text", "text": "b"}]}
    frames = [
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "r", "summary": []}},
        {"type": "response.output_item.done", "output_index": 0, "item": reasoning_done},
        {"type": "response.completed", "response": {"id": "res", "status": "completed", "output": [reasoning_final, msg]}},
    ]
    with pytest.raises(ValueError):
        assemble_native("responses", MIME, _sse(frames), report={})


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content", "reasoning_details"])
def test_chat_tool_sse_allows_reasoning_fields_without_mixing_arguments(field):
    args = json.dumps(ARGS)
    events = [
        {
            "id": "chat-1",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        field: "thinking step",
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": args[:10]}}
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chat-1",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        field: "more thoughts",
                        "tool_calls": [{"index": 0, "function": {"arguments": args[10:]}}],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {"id": "chat-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    assembled = assemble("chat", MIME, body)
    msg = assembled["choices"][0]["message"]
    assert msg["content"] is None
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == ARGS


def test_live_session_tolerates_transient_failures_up_to_three_and_resets_streak(monkeypatch):
    ep = live.Endpoint("gateway.example", None, "/v1/chat/completions", "KYA_GATEWAY_KEY", "m", True)
    session = live._Session(ep, "secret", 2048, max_transient_failures=live.MAX_TRANSIENT_FAILURES)
    target = core.Target("candidate", "chat", "m")
    req = lambda name: core.Request(target, name, 1, False, {})

    responses = iter(
        [
            core.Reply(503, "text/plain", b"busy"),
            core.Reply(502, "text/plain", b"gw"),
            core.Reply(200, "application/json", b"{}"),  # resets streak!
            core.Reply(503, "text/plain", b"busy"),
            OSError("timeout"),
            core.Reply(504, "text/plain", b"gw timeout"),  # 3rd consecutive -> stopped!
        ]
    )

    def fake_post(r, endpoint, key, cap):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(live, "_post", fake_post)

    assert session(req("s1")).status == 503 and not session.stopped
    assert session(req("s2")).status == 502 and not session.stopped
    assert session(req("s3")).status == 200 and not session.stopped and session.transient_streak == 0
    assert session(req("s4")).status == 503 and not session.stopped
    with pytest.raises(OSError):
        session(req("s5"))
    assert not session.stopped and session.transient_streak == 2
    assert session(req("s6")).status == 504 and session.stopped
    with pytest.raises(RuntimeError, match="stopped"):
        session(req("s7"))
    assert "s7" in session.skipped


@pytest.mark.parametrize("code", [401, 402, 403, 407, 429])
def test_live_session_stops_immediately_on_fatal_access_or_quota(monkeypatch, code):
    ep = live.Endpoint("gateway.example", None, "/v1/chat/completions", "KYA_GATEWAY_KEY", "m", True)
    session = live._Session(ep, "secret", 2048, max_transient_failures=live.MAX_TRANSIENT_FAILURES)
    target = core.Target("candidate", "chat", "m")
    monkeypatch.setattr(live, "_post", lambda *a, **kw: core.Reply(code, "application/json", b"{}"))
    assert session(core.Request(target, "s1", 1, False, {})).status == code
    assert session.stopped is True


def test_chat_text_sse_allows_cost_populated_in_final_usage_trailer():
    from kya.stream_usage import extract
    from kya.textstream import assemble_text

    base_usage = {
        "prompt_tokens": 22,
        "completion_tokens": 22,
        "total_tokens": 44,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 16},
    }
    for first_usage in ({**base_usage, "cost": None}, dict(base_usage)):
        events = [
            {"id": "chat-cost", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "KYA_OK"}, "finish_reason": None}]},
            {"id": "chat-cost", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": first_usage},
            {"id": "chat-cost", "choices": [], "usage": {**base_usage, "cost": 8.712e-05}},
        ]
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        assembled = assemble_text("chat", MIME, body)
        assert assembled["choices"][0]["message"]["content"] == "KYA_OK"
        assert assembled["usage"]["cost"] == 8.712e-05
        extracted = extract("chat", body)
        assert extracted["usage"]["total_tokens"] == 44 and extracted["usage"]["cost"] == 8.712e-05


def test_chat_text_sse_still_rejects_token_or_non_null_cost_conflicts_in_trailer():
    from kya.stream_usage import extract
    from kya.textstream import assemble_text

    base_usage = {"prompt_tokens": 22, "completion_tokens": 22, "total_tokens": 44}
    # Token count mismatch must still fail
    events_bad_tokens = [
        {"id": "chat-bad", "choices": [{"index": 0, "delta": {"content": "KYA_OK"}, "finish_reason": None}]},
        {"id": "chat-bad", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": base_usage},
        {"id": "chat-bad", "choices": [], "usage": {**base_usage, "completion_tokens": 23, "total_tokens": 45}},
    ]
    body_bad_tokens = "".join(f"data: {json.dumps(e)}\n\n" for e in events_bad_tokens) + "data: [DONE]\n\n"
    with pytest.raises(ValueError):
        assemble_text("chat", MIME, body_bad_tokens)
    assert extract("chat", body_bad_tokens)["usage"] == []

    # Conflicting non-null cost must still fail
    events_bad_cost = [
        {"id": "chat-bad2", "choices": [{"index": 0, "delta": {"content": "KYA_OK"}, "finish_reason": None}]},
        {"id": "chat-bad2", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {**base_usage, "cost": 0.001}},
        {"id": "chat-bad2", "choices": [], "usage": {**base_usage, "cost": 0.002}},
    ]
    body_bad_cost = "".join(f"data: {json.dumps(e)}\n\n" for e in events_bad_cost) + "data: [DONE]\n\n"
    with pytest.raises(ValueError):
        assemble_text("chat", MIME, body_bad_cost)
    assert extract("chat", body_bad_cost)["usage"] == []


def test_gemini_sse_drops_trailing_empty_text_part_for_turn2_history():
    call = {"functionCall": {"name": "lookup_order", "args": ARGS, "id": "call_1"}, "thoughtSignature": "sig"}
    frames = [
        {"responseId": "g1", "candidates": [{"content": {"role": "model", "parts": [call]}}]},
        {"responseId": "g1", "candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP"}]},
    ]
    reply = assemble_native("gemini", MIME, _sse(frames))
    assert reply["candidates"][0]["content"]["parts"] == [call]

    # Empty text-only stream must still fail
    empty_only = [
        {"responseId": "g2", "candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP"}]},
    ]
    with pytest.raises(ValueError):
        assemble_native("gemini", MIME, _sse(empty_only))


def test_chat_text_and_tool_sse_allow_reasoning_signature():
    from kya.textstream import assemble_text

    events = [
        {"id": "rq-1", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_signature": "gAAA..."}, "finish_reason": None}]},
        {"id": "rq-1", "choices": [{"index": 0, "delta": {"content": "KYA_OK"}, "finish_reason": None}]},
        {"id": "rq-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    assembled = assemble_text("chat", MIME, body)
    assert assembled["choices"][0]["message"]["content"] == "KYA_OK"
    assert assembled["_has_reasoning_fields"] is True
