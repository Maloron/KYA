"""Check detector exchanges through the real request encoder without network access."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kya import Target, demo, live
from kya.fingerprint_api import ask

PROMPT = "  Вопрос\nс новой строки. "
ANSWER = "  A, 3\nB, 4\n"


@pytest.fixture(autouse=True)
def connection(monkeypatch, capsys):
    factory = Mock()
    monkeypatch.setattr(live.http.client, "HTTPSConnection", factory)
    response = factory.return_value.getresponse.return_value
    response.status = 200
    response.getheader.return_value = "Application/JSON; charset=utf-8"
    yield factory
    assert capsys.readouterr() == ("", "")


def setup_target(api, gateway=False):
    target = Target("candidate" if gateway else "reference", api, "model-a")
    args = SimpleNamespace(
        api=api,
        model=target.model,
        base_url="https://gateway.example/v1",
        gateway_model="model-b",
        gateway_auth="bearer",
    )
    return target, live._endpoint(args, gateway)


@pytest.mark.parametrize("api", live.DEFAULTS)
@pytest.mark.parametrize("gateway", [False, True])
def test_prompt_and_visible_text(connection, api, gateway):
    target, endpoint = setup_target(api, gateway)
    reply = demo._text(api, ANSWER, False)
    if api == "messages":
        reply["content"].insert(0, {"type": "thinking", "thinking": "hidden"})
        reply["content"].insert(1, {"type": "redacted_thinking", "data": "hidden"})
    elif api == "chat":
        reply["choices"][0]["message"]["reasoning_content"] = "hidden"
    elif api == "responses":
        reply["output"].insert(0, {"type": "reasoning", "summary": [{"text": "hidden"}]})
    else:
        reply["candidates"][0]["content"]["parts"].insert(0, {"thought": True, "text": "hidden"})
    conn = connection.return_value
    conn.getresponse.return_value.read.return_value = json.dumps(reply).encode()
    assert ask(target, endpoint, "fixture", PROMPT, 512) == (200, ANSWER)
    conn.request.assert_called_once()
    conn.close.assert_called_once()
    assert connection.call_args.args[0] == endpoint.host
    method, path = conn.request.call_args.args
    headers = conn.request.call_args.kwargs["headers"]
    body = json.loads(conn.request.call_args.kwargs["body"])
    assert method == "POST" and headers["Accept"] == "application/json"
    if gateway or api in ("chat", "responses"):
        assert headers["Authorization"] == "Bearer fixture"
    else:
        assert headers["x-api-key" if api == "messages" else "x-goog-api-key"] == "fixture"
    model = "model-b" if gateway else "model-a"
    if api == "gemini":
        assert path == f"{endpoint.path}/models/{model}:generateContent"
        assert body == {
            "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
            "generationConfig": {"maxOutputTokens": 512},
        }
    else:
        assert path == endpoint.path
        expected = {"model": model, live.LIMIT_FIELDS[api]: 512}
        expected["input" if api == "responses" else "messages"] = [{"role": "user", "content": PROMPT}]
        if api == "responses":
            expected["store"] = False
        assert body == expected


@pytest.mark.parametrize("api", live.DEFAULTS)
@pytest.mark.parametrize("event", ["truncated", "tool", "error", "blank"])
def test_no_partial_samples(connection, api, event):
    reply = demo._text(api, " " if event == "blank" else ANSWER, False)
    if event == "tool":
        reply = demo.first(api)
    if event == "error":
        reply["error"] = {"message": "discard"}
    if event == "truncated":
        if api == "chat":
            reply["choices"][0]["finish_reason"] = "length"
        elif api == "messages":
            reply["stop_reason"] = "max_tokens"
        elif api == "responses":
            reply["status"] = "incomplete"
        else:
            reply["candidates"][0]["finishReason"] = "MAX_TOKENS"
    connection.return_value.getresponse.return_value.read.return_value = json.dumps(reply).encode()
    assert ask(*setup_target(api), "fixture", PROMPT) == (200, "")


@pytest.mark.parametrize("status", [302, 401, 429, 503])
def test_no_http_retries(connection, status):
    conn = connection.return_value
    conn.getresponse.return_value.status = status
    conn.getresponse.return_value.read.return_value = json.dumps(demo._text("chat", ANSWER, False)).encode()
    assert ask(*setup_target("chat"), "fixture", PROMPT) == (status, "")
    conn.request.assert_called_once()
    assert json.loads(conn.request.call_args.kwargs["body"])["max_completion_tokens"] == 2048


@pytest.mark.parametrize("body", [b"\xff", b"[]", b"{}", b'{"a":1,"a":2}', b'{"choices":[null]}'])
def test_invalid_response(connection, body):
    connection.return_value.getresponse.return_value.read.return_value = body
    assert ask(*setup_target("chat"), "fixture", PROMPT) == (200, "")


def test_reject_stream_and_hide_transport_exception(connection):
    conn = connection.return_value
    conn.getresponse.return_value.getheader.return_value = "text/event-stream"
    conn.getresponse.return_value.read.return_value = json.dumps(demo._text("chat", ANSWER, False)).encode()
    assert ask(*setup_target("chat"), "fixture", PROMPT) == (200, "")
    conn.getresponse.side_effect = OSError("private transport details")
    assert ask(*setup_target("chat"), "fixture", PROMPT) == (0, "")
    assert conn.request.call_count == conn.close.call_count == 2


@pytest.mark.parametrize("prompt, cap", [(" ", 512), (PROMPT, 0), (PROMPT, 8193), (PROMPT, True)])
def test_validate_before_sending(connection, prompt, cap):
    with pytest.raises(ValueError):
        ask(*setup_target("chat"), "fixture", prompt, cap)
    connection.assert_not_called()
