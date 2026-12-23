"""Provider rejections and protocol violations must remain distinguishable after HTTP 200."""

import json

import pytest

from kya import Reply, Target, contract, demo, parallel, profile, quality, run_suite

CASES = {s.name: s for s in profile("extended")}
FORMATS = [(api, "strict") for api in contract.APIS] + [("chat", "litellm"), ("responses", "litellm")]
DONE = "data: [DONE]\n\n"
PRIVATE = "private-provider-message"
ERRORS = {
    "messages": {"type": "error", "error": {"type": "overloaded_error", "message": PRIVATE}},
    "responses": {
        "type": "response.failed",
        "response": {"status": "failed", "error": {"code": "server_error", "message": PRIVATE}},
    },
    "chat": {"error": {"type": "server_error", "message": PRIVATE, "code": None}},
    "gemini": {"error": {"code": 503, "message": PRIVATE, "status": "UNAVAILABLE"}},
}
PREFIXES = {
    "messages": {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}},
    "responses": {"type": "response.created", "response": {"id": "r", "status": "in_progress"}},
    "chat": {"id": "a", "choices": [{"index": 0, "delta": {"content": "partial"}}]},
    "gemini": {"responseId": "g", "candidates": [{"content": {"parts": [{"text": "partial"}]}}]},
}


def frame(obj):
    event = "event: " + obj["type"] + "\n" if "type" in obj else ""
    return event + "data: " + json.dumps(obj) + "\n\n"


@pytest.mark.parametrize(
    "api,body,expected",
    [
        ("messages", {"type": "error", "error": {"type": "rate_limit_error", "message": PRIVATE}}, "quota"),
        (
            "responses",
            {"status": "failed", "error": {"code": "insufficient_quota", "message": PRIVATE}},
            "quota",
        ),
        ("chat", {"error": {"code": "invalid_api_key", "message": PRIVATE}}, "access"),
        ("chat", {"error": {"message": PRIVATE}}, "unknown"),
        ("gemini", {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": PRIVATE}}, "request"),
        ("gemini", {"error": {"code": 503, "message": PRIVATE}}, "upstream"),
        (
            "responses",
            {"status": "completed", "error": {"code": "server_error", "message": PRIVATE}},
            "unknown",
        ),
    ],
)
def test_json_api_errors_under_http_200(api, body, expected):
    from kya import monitor

    def peer(req):
        return Reply(200, "application/json", json.dumps(body))

    for name in ("text.json", "tool.json", "usage.json"):
        result = run_suite(
            [Target("sample", api, "model")], {"sample": peer}, max_calls=2, scenarios=[CASES[name]]
        )
        row = result["rows"][0]
        assert row["status"] == "FAIL" and row["http"] == [200]
        assert monitor._outcome(row, None) == expected
        assert PRIVATE not in json.dumps(result)


def check(api, data, mode="strict", scenario="text.sse", turn=1):
    def peer(req):
        if req.turn < turn:
            return demo.transport(req)
        return Reply(200, "text/event-stream; charset=utf-8", data)

    case = CASES[scenario]
    target = Target("sample", api, "model", mode)
    result = run_suite([target], {"sample": peer}, max_calls=case.calls, scenarios=[case])
    assert PRIVATE not in json.dumps(result)
    row = result["rows"][0]
    assert row["status"] == "FAIL" and row["http"] == [200] * turn
    assert row["calls"] == turn and "stream_profile_hint" not in row
    return row["reason"]


@pytest.mark.parametrize("api,mode", FORMATS)
@pytest.mark.parametrize("scenario,turn", [("text.sse", 1), ("tool.sse", 1), ("tool.sse", 2)])
def test_error_frame_after_partial_output(api, mode, scenario, turn):
    body = "\ufeff: ping\n\n" + frame(PREFIXES[api]) + frame(ERRORS[api])
    if mode == "litellm":
        body += DONE
    assert check(api, body.replace("\n", "\r\n").encode(), mode, scenario, turn) == "upstream_error"


@pytest.mark.parametrize("api,mode", FORMATS)
def test_failure_never_grades_a_partial_quality_round(api, mode):
    marks = {}
    case = quality.scenario("quality.sse", marks)
    target = Target("sample", api, "model", mode)

    def peer(req):
        if req.turn == 3:
            return Reply(200, "text/event-stream", frame(ERRORS[api]))
        return quality.simulated(req)

    result = run_suite([target], {"sample": peer}, max_calls=case.calls, scenarios=[case])
    row = result["rows"][0]
    assert row["reason"] == "upstream_error" and row["calls"] == 3
    assert quality.score(marks)["accuracy_pct"] is None and len(marks) == 2
    assert PRIVATE not in json.dumps(result)


@pytest.mark.parametrize("api,mode", FORMATS)
def test_never_promote_broken_or_contradictory_streams(api, mode):
    event = frame(ERRORS[api])
    completed = demo._text(api, "done", True)["sse"]
    for data in (
        event[:-1],
        event + event,
        event + frame(PREFIXES[api]),
        event + DONE + DONE,
        DONE + event,
        completed + event,
        "data: {\n\n" + event,
        event + "data: {\n\n",
        "data: {}\n\n" + event,
        "event: other\n" + event,
        event.replace('"message":', '"message":"duplicate", "message":'),
        event.replace(PRIVATE, ""),
        event.replace(PRIVATE, "\\ud800"),
        frame(dict(ERRORS[api], choices=[{}])),
        frame({"type": "error", "error": {"message": PRIVATE}}),
        frame({"error": {"message": PRIVATE}}),
    ):
        assert check(api, data, mode) == "invalid_stream"


@pytest.mark.parametrize("mode", ["strict", "litellm"])
def test_responses_top_level_event_or_failed_snapshot(mode):
    error = {"type": "error", "code": "server_error", "message": PRIVATE}
    assert check("responses", frame(error), mode) == "upstream_error"
    assert check("responses", frame(ERRORS["responses"]), mode) == "upstream_error"
    prefix = frame(PREFIXES["responses"])
    for change in (
        {"status": "completed"},
        {"status": "incomplete"},
        {"error": None},
        {"error": {"message": PRIVATE}},
        {"id": "different"},
    ):
        reply = dict(ERRORS["responses"]["response"], **change)
        assert (
            check("responses", prefix + frame({"type": "response.failed", "response": reply}), mode)
            == "invalid_stream"
        )


@pytest.mark.parametrize(
    "api,error",
    [
        ("chat", {"type": "server_error", "code": 200}),
        ("chat", {"type": 503}),
        ("chat", {"code": "."}),
        ("chat", {"type": None, "code": ""}),
        ("messages", {"type": "message"}),
        ("gemini", {"code": True}),
        ("gemini", {"code": 200, "status": "OK"}),
        ("gemini", {"code": 503, "status": "OK"}),
    ],
)
def test_message_with_no_reliable_error_marker(api, error):
    obj = dict(ERRORS[api], error=dict(error, message=PRIVATE))
    assert check(api, frame(obj)) == "invalid_stream"


@pytest.mark.parametrize("api", contract.APIS)
def test_direct_decode_has_the_same_diagnostic_and_requires_sse(api):
    obj = {"sse": frame(ERRORS[api]), "content_type": "text/event-stream"}
    with pytest.raises(contract.Violation, match="^upstream_error$"):
        contract.decode(api, obj, tool=False)
    with pytest.raises(contract.Violation, match="^invalid_stream$"):
        contract.decode(api, dict(obj, content_type="application/json"), tool=False)


@pytest.mark.parametrize(
    "api,fields,reason",
    [
        ("messages", {"type": "rate_limit_error"}, "upstream_quota"),
        ("messages", {"type": "authentication_error"}, "upstream_access"),
        ("messages", {"type": "permission_error"}, "upstream_access"),
        ("messages", {"type": "invalid_request_error"}, "upstream_request"),
        ("messages", {"type": "future_error"}, "upstream_unknown"),
        ("chat", {"code": 429}, "upstream_quota"),
        ("chat", {"code": "402"}, "upstream_quota"),
        ("chat", {"type": "insufficient_quota"}, "upstream_quota"),
        ("chat", {"code": 422}, "upstream_request"),
        ("chat", {"code": 403}, "upstream_access"),
        ("chat", {"type": "other", "code": 504}, "upstream_error"),
        ("chat", {"type": "server_error", "code": 429}, "upstream_unknown"),
        ("chat", {"code": 404}, "upstream_unknown"),
        ("chat", {"code": "unknown"}, "upstream_unknown"),
        ("responses", {"code": "invalid_api_key"}, "upstream_access"),
        ("responses", {"code": "rate_limit_exceeded"}, "upstream_quota"),
        ("responses", {"code": "context_length_exceeded"}, "upstream_request"),
        ("responses", {"code": "unrecognized_code"}, "upstream_unknown"),
        ("gemini", {"code": 429, "status": "RESOURCE_EXHAUSTED"}, "upstream_quota"),
        ("gemini", {"code": 401, "status": "UNAUTHENTICATED"}, "upstream_access"),
        ("gemini", {"code": 400, "status": "INVALID_ARGUMENT"}, "upstream_request"),
        ("gemini", {"code": 500, "status": "INTERNAL"}, "upstream_error"),
        ("gemini", {"code": 503, "status": "RESOURCE_EXHAUSTED"}, "upstream_unknown"),
    ],
)
def test_only_machine_codes_classify_not_message_or_body(api, fields, reason):
    error = dict(fields, message=PRIVATE + " 429 503 server_error invalid_request_error")
    obj = dict(ERRORS[api], error=error)
    if api == "responses":
        obj = {"type": "response.failed", "response": {"status": "failed", "error": error}}
    # This profile also checks that the diagnostic allowlist covers non-default cases.
    for mode in ["strict", "litellm"] if api in ("chat", "responses") else ["strict"]:
        assert check(api, frame(obj), mode, "structured.sse") == reason


def test_azure_metadata_must_match_the_following_chunk_before_a_chat_error():
    base = {"object": "chat.completion.chunk", "model": "model", "created": 123}
    first = frame(dict(base, id="", choices=[]))
    chunk = dict(base, **PREFIXES["chat"])
    assert check("chat", first + frame(chunk) + frame(ERRORS["chat"]), "litellm") == "upstream_error"
    chunk["model"] = "different"
    assert check("chat", first + frame(chunk) + frame(ERRORS["chat"]), "litellm") == "invalid_stream"


@pytest.mark.parametrize("mode", ["strict", "litellm"])
def test_summary_and_finished_text_are_valid_prefixes_of_a_failed_response(mode):
    part = {"type": "summary_text", "text": "test"}
    summary = {"output_index": 0, "item_id": "s", "summary_index": 0}
    text = {"output_index": 1, "item_id": "m", "content_index": 0}
    frames = [
        {"type": "response.reasoning_summary_part.added", **summary, "part": dict(part, text="")},
        {"type": "response.reasoning_summary_text.delta", **summary, "delta": "test"},
        {"type": "response.reasoning_summary_text.done", **summary, "text": "test"},
        {"type": "response.reasoning_summary_part.done", **summary, "part": part},
        {"type": "response.output_text.delta", **text, "delta": "answer"},
        {"type": "response.output_text.done", **text, "text": "answer"},
    ]
    error = {"code": "rate_limit_exceeded", "message": PRIVATE}
    end = frame({"type": "response.failed", "response": {"status": "failed", "error": error}})
    for length in (2, 4, 6):
        body = "".join(map(frame, frames[:length])) + end
        assert check("responses", body, mode) == "upstream_quota"
    frames[1]["summary_index"] = False
    assert check("responses", "".join(map(frame, frames)) + end, mode) == "invalid_stream"


@pytest.mark.parametrize("mode", ["strict", "litellm"])
@pytest.mark.parametrize("api", ["chat", "responses"])
def test_parallel_call_prefix_retains_error_until_the_protocol_is_broken(api, mode):
    frames = list(parallel._demo_frames(api, parallel._demo_first(api)))[:-1]
    end = frame(ERRORS[api])
    assert check(api, "".join(map(frame, frames)) + end, mode, "parallel.sse") == "upstream_error"
    if api == "chat":
        frames[1]["choices"][0]["delta"]["tool_calls"] = [None]
    else:
        frames[1]["item_id"] = "other"
    assert check(api, "".join(map(frame, frames)) + end, mode, "parallel.sse") == "invalid_stream"


@pytest.mark.parametrize("mode", ["strict", "litellm"])
def test_error_cannot_hide_crossed_item_identifiers(mode):
    first = {
        "type": "response.output_text.delta",
        "output_index": 0,
        "content_index": 0,
        "item_id": "a",
        "delta": "example",
    }
    done = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item_id": "b",
        "item": {"id": "a", "type": "message"},
    }
    for second in (dict(first, item_id="b"), dict(first, output_index=1), done):
        body = frame(first) + frame(second) + frame(ERRORS["responses"])
        assert check("responses", body, mode) == "invalid_stream"
    finish = dict(first, type="response.output_text.done", text=first["delta"])
    del finish["delta"]
    for extra in (first, finish):
        body = frame(first) + frame(finish) + frame(extra) + frame(ERRORS["responses"])
        assert check("responses", body, mode) == "invalid_stream"
    error = {"code": "server_error", "type": "rate_limit_error", "message": PRIVATE}
    conflict = frame({"type": "response.failed", "response": {"status": "failed", "error": error}})
    assert check("responses", conflict, mode) == "upstream_unknown"
