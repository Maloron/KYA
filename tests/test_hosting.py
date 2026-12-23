import json
from http.client import HTTPMessage

import pytest

from kya import hosting

_DONE = b"data: [DONE]\n\n"
_FILTER = {"content_filter_results": {"hate": {"filtered": False, "severity": "safe"}}}
_PROMPT = {"prompt_filter_results": [{"prompt_index": 0, **_FILTER}]}
_TOOL = {"type": "tool_use", "name": "lookup", "id": "toolu_bdrk_private", "input": {}}
_CALL = {"type": "function", "id": "toolu_bdrk_private", "function": {"name": "lookup", "arguments": "{}"}}


def _json(obj):
    return json.dumps(obj).encode()


def _sse(*frames):
    return b"".join(b"data: " + _json(frame) + b"\r\n\r\n" for frame in frames)


def _chat(stream=False, *, choice=None, message=None, **extra):
    kind = "chat.completion.chunk" if stream else "chat.completion"
    key = "delta" if stream else "message"
    value = {"role": "assistant", "content": "ok", **(message or {})}
    item = {key: value, "index": 0, "finish_reason": "stop", **(choice or {})}
    return {"object": kind, "choices": [item], **extra}


def _message(**extra):
    return {"type": "message", "role": "assistant", "content": [], **extra}


def _messages_stream(message, block):
    return b"event: message_start\r\n" + _sse(
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": block},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    )


@pytest.mark.parametrize("choice", [_FILTER, {"provider_specific_fields": _FILTER}])
def test_azure_json_and_sse(choice):
    assert hosting.hints([], _json(_chat(choice=choice))) == ["azure.filter"]
    chunk = _chat(True, choice=choice)
    assert hosting.hints([], _sse(chunk) + _DONE) == ["azure.filter"]


def test_azure_prompt_prelude_is_only_useful_with_a_complete_response():
    prelude = {"object": "", "id": "", "choices": [], **_PROMPT}
    assert hosting.hints([], _json(_chat(**_PROMPT))) == ["azure.filter"]
    assert hosting.hints([], _sse(prelude, _chat(True)) + _DONE) == ["azure.filter"]
    assert hosting.hints([], _sse(prelude) + _DONE) == []


@pytest.mark.parametrize("value", [None, {}, {"hate": {}}, "private", []])
def test_empty_or_malformed_filters_are_ignored(value):
    item = {"content_filter_results": value}
    for prompts in ([], [{}], [item]):
        assert hosting.hints([], _json(_chat(choice=item, prompt_filter_results=prompts))) == []


@pytest.mark.parametrize("kind", ["tool_use", "server_tool_use"])
def test_claude_json_and_sse_return_only_fixed_labels(kind):
    message = _message(id="msg_bdrk_private")
    tool = dict(_TOOL, type=kind)
    expected = ["bedrock.message_id", "bedrock.tool_id"]
    assert hosting.hints([], _json(dict(message, content=[tool]))) == expected
    assert hosting.hints([], _messages_stream(message, tool)) == expected


@pytest.mark.parametrize("prefix", ["msg_bdrk_", "chatcmpl-msg_bdrk_"])
def test_chat_json_and_sse_return_only_fixed_labels(prefix):
    values = {"id": prefix + "private", "message": {"tool_calls": [_CALL], "content": None}}
    expected = ["bedrock.message_id", "bedrock.tool_id"]
    assert hosting.hints([], _json(_chat(**values))) == expected
    assert hosting.hints([], _sse(_chat(True, **values)) + _DONE) == expected


def test_require_response_context_and_typed_tools():
    for obj in ({"id": "msg_bdrk_private"}, {"id": "chatcmpl-msg_bdrk_private"}, {"tool_calls": [_CALL]}):
        assert hosting.hints([], _json(obj)) == []
    for block in ({"id": _TOOL["id"]}, dict(_TOOL, type="text"), _CALL):
        assert hosting.hints([], _json(_message(content=[block]))) == []
        assert hosting.hints([], _messages_stream(_message(), block)) == []
    for call in ({"id": _CALL["id"]}, _TOOL):
        assert hosting.hints([], _json(_chat(message={"tool_calls": [call]}))) == []


@pytest.mark.parametrize("status", ["failed", "incomplete", "error", "cancelled"])
def test_bad_status_suppresses_body(status):
    for result in (_chat(status=status, **_PROMPT), _message(status=status, content=[_TOOL])):
        assert hosting.hints([], _json(result)) == []
    assert hosting.hints([], _sse(_chat(True, status=status, **_PROMPT)) + _DONE) == []
    assert hosting.hints([], _messages_stream(_message(status=status), _TOOL)) == []
    completed = {"type": "response.completed", "response": {"status": status, **_PROMPT}}
    assert hosting.hints([], _sse(completed)) == []


@pytest.mark.parametrize(
    "error",
    [
        b"event: error\n" + _sse(_chat(True, error=None)),
        _sse({"error": {"message": "private"}}),
        _sse({"type": "error", "error": None}),
        _sse({"type": "response.failed"}),
        _sse({"type": "response.incomplete"}),
        _sse(_chat(True, choice={"finish_reason": "error"})),
    ],
)
def test_any_error_invalidates_earlier_metadata(error):
    prefix = _sse(_chat(True, **_PROMPT))
    assert hosting.hints([], prefix + error + _DONE) == []
    assert hosting.hints([], prefix + _DONE + error) == []


def test_require_terminal_frame_and_reject_trailing_events():
    start = _sse({"type": "message_start", "message": _message(id="msg_bdrk_private")})
    chat = _sse(_chat(True, **_PROMPT))
    response = _sse({"type": "response.created", "response": {"status": "in_progress", **_PROMPT}})
    completed = _sse({"type": "response.completed", "response": {"status": "completed", **_PROMPT}})
    for prefix, terminal in ((start, _sse({"type": "message_stop"})), (chat, _DONE), (response, completed)):
        assert hosting.hints([], prefix + terminal)
        assert hosting.hints([], prefix) == []
        assert hosting.hints([], prefix + terminal.rstrip(b"\r\n") + b"\n") == []
        assert hosting.hints([], prefix + terminal + _sse(_chat(True, id="msg_bdrk_private"))) == []
        assert hosting.hints([], prefix + terminal + terminal) == []
    assert hosting.hints([], start + _DONE) == []
    assert hosting.hints([], chat + completed) == []


def test_header_names_only_and_mixed_evidence():
    for name in ("X-MS-Region", "apim-request-id", "x-amzn-requestid", "x-amzn-bedrock-"):
        assert hosting.hints([name], b"") == []
    headers = {"X-MS-REGION": "private", "Apim-Request-Id": "private", "X-Amzn-Bedrock-Trace": "private"}
    body = _json(_chat(id="msg_bdrk_private", message={"tool_calls": [_CALL]}, **_PROMPT))
    labels = hosting.hints(iter(headers), body)
    assert labels == [
        "azure.filter",
        "azure.headers",
        "bedrock.headers",
        "bedrock.message_id",
        "bedrock.tool_id",
    ]
    assert hosting.summarize(iter(labels)) == "conflicting"
    assert hosting.hints({"other": "x-amzn-bedrock-trace"}, b"") == []


@pytest.mark.parametrize("factory", [dict, HTTPMessage])
@pytest.mark.parametrize("empty", [None, "", "  \t"])
def test_empty_header_values_are_ignored(factory, empty):
    headers = factory()
    headers["X-MS-Region"] = "private"
    headers["Apim-Request-Id"] = empty
    headers["X-Amzn-Bedrock-Trace"] = empty
    assert hosting.hints(headers, b"") == []
    assert hosting.hints(list(headers), b"") == ["azure.headers", "bedrock.headers"]


@pytest.mark.parametrize("factory", [dict, HTTPMessage])
def test_aws_eventstream_is_only_supplemental(factory):
    headers = factory()
    headers["Content-Type"] = " Application/Vnd.Amazon.EventStream ; parameter=private"
    signals = hosting.hints(headers, b"")
    assert signals == ["bedrock.eventstream"]
    assert hosting.summarize(signals) == "unknown"
    assert hosting.summarize(signals + ["azure.headers"]) == "azure_possible"
    headers["X-Amzn-Bedrock-Trace"] = "private"
    assert hosting.hints(headers, b"") == ["bedrock.eventstream", "bedrock.headers"]
    assert hosting.summarize(hosting.hints(headers, b"")) == "bedrock_possible"
    assert hosting.hints({"content-type": "application/vnd.amazon.eventstream.extra"}, b"") == []


def test_ignore_text_tool_arguments_extra_fields_and_errors():
    fake = {"id": "msg_bdrk_private", "content": [_TOOL], **_PROMPT}
    text = json.dumps(fake)
    message = {
        "content": text,
        "tool_calls": [{"function": {"name": "toolu_bdrk_private", "arguments": text}}],
    }
    frame = _chat(metadata=fake, message=message)
    native = _message(content=[{"type": "tool_use", "input": fake}, {"type": "text", "text": text}])
    for item in (
        frame,
        native,
        {"error": fake},
        dict(fake, type="error"),
        dict(fake, error={"message": text}),
    ):
        assert hosting.hints([], _json(item)) == []
    assert hosting.hints([], _sse(_chat(True, metadata=fake, message=message)) + _DONE) == []
    assert hosting.hints([], b"event: error\n" + _sse(fake)) == []


def test_ignore_invalid_or_unrelated_metadata():
    frame = {
        "id": "other-msg_bdrk_private",
        "content": [None, {"id": "toolu_bdrk_"}, {"type": "text", "id": "toolu_bdrk_private"}],
        "prompt_filter_results": "private",
        "choices": [
            {"content_filter_results": None, "provider_specific_fields": False},
            {"message": {"role": "user", "tool_calls": [{"id": "toolu_bdrk_private"}]}},
        ],
    }
    assert hosting.hints([], _json(frame)) == []
    assert hosting.hints([], _json({"id": "msg_bdrk_private", "role": "user"})) == []


@pytest.mark.parametrize(
    "body",
    [
        b"\xff",
        b'{"id":"other","id":"msg_bdrk_x"}',
        b'data: {"id":"msg_bdrk_x"}',
        b'data: {"id":"msg_bdrk_x"}\n\ndata: {\n\n',
        b'data: [DONE]\n\ndata: {"id":"msg_bdrk_x"}\n\n',
        b'{"id":"msg_bdrk_x"}' + b" " * hosting._MAX_BYTES,
    ],
    ids=["utf8", "duplicate", "truncated", "malformed", "after-done", "oversize"],
)
def test_unusable_body_preserves_only_independent_headers(body):
    assert hosting.hints(["Apim-Request-Id", "X-MS-Region"], body) == ["azure.headers"]


def test_decoder_recursion_failure_keeps_headers(monkeypatch):
    def too_deep(_raw):
        raise RecursionError

    monkeypatch.setattr(hosting, "parse_json", too_deep)
    test_unusable_body_preserves_only_independent_headers(b'{"id":"msg_bdrk_x"}')


def test_summary_uses_only_declared_signals():
    for label in ("azure.headers", "azure.filter"):
        assert hosting.summarize([label, label, "bedrock.fake"]) == "azure_possible"
    for label in ("bedrock.headers", "bedrock.message_id", "bedrock.tool_id"):
        assert hosting.summarize([label, "azure.private"]) == "bedrock_possible"
    assert hosting.summarize([]) == hosting.summarize(["azure.fake", "bedrock.fake", None]) == "unknown"
