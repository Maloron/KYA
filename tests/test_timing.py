"""Synthetic HTTP exchanges with explicit arrival times. No model or socket."""

import http.client
import io
import json
from types import SimpleNamespace

import pytest

from kya import core, demo, live, timing


@pytest.fixture
def wire(monkeypatch):
    state = SimpleNamespace(now=0, events=[], status=200, closed=False, limits=[])

    class Fake:
        def __init__(self, host, port, timeout):
            self.status = state.status
            self.sock = SimpleNamespace(settimeout=state.limits.append)
            state.timeout = timeout

        def request(self, method, path, body, headers):
            state.body = json.loads(body)
            state.now = 0.01

        def getresponse(self):
            state.now = 0.02
            if getattr(state, "error", False):
                raise OSError("private")
            return self

        def getheader(self, key):
            return state.mime

        def read1(self, maximum):
            if not state.events:
                return b""
            state.now, data = state.events.pop(0)
            if isinstance(data, Exception):
                raise data
            assert len(data) <= maximum
            return data

        def close(self):
            state.closed = True

    def exchange(api, *, stream=True, timeout=1, include_usage=True):
        state.mime = "text/event-stream; charset=utf-8" if stream else "application/json"
        state.observer = timing.Timing(include_usage=include_usage)
        req = core.Request(core.Target("sample", api, "test"), "text", 1, stream, {})
        endpoint = live.Endpoint("example.org", None, "/v1", "UNUSED", "test", True)
        return live._post(req, endpoint, "fixture", 64, timing=state.observer, timeout=timeout)

    monkeypatch.setattr(timing, "perf_counter", lambda: state.now)
    monkeypatch.setattr(live.http.client, "HTTPSConnection", Fake)
    state.exchange = exchange
    return state


def frame(obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def test_exchange_phases_are_separate_and_missing_times_stay_unknown(wire):
    wire.events = [(0.08, b"{}")]
    wire.exchange("responses", stream=False)
    phases = wire.observer.phases()
    assert phases == {"connect_and_send_ms": 10, "wait_headers_ms": 10, "receive_ms": 60}
    assert sum(phases.values()) == wire.observer.metrics()["total_ms"]
    wire.now = 0
    wire.error = True
    with pytest.raises(OSError):
        wire.exchange("chat")
    assert wire.observer.phases() == {
        "connect_and_send_ms": 10,
        "wait_headers_ms": None,
        "receive_ms": None,
    }


@pytest.mark.parametrize(
    "api,early,text,finish",
    [
        (
            "chat",
            {"choices": [{"delta": {"role": "assistant", "reasoning": "secret", "content": " "}}]},
            {"choices": [{"delta": {"content": "Я"}}]},
            {"choices": [], "usage": {"completion_tokens": 10}},
        ),
        (
            "responses",
            {"type": "response.reasoning_summary_text.delta", "delta": "secret"},
            {"type": "response.output_text.delta", "delta": "Я"},
            {"type": "response.completed", "response": {"usage": {"output_tokens": 10}}},
        ),
        (
            "messages",
            {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "secret"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Я"}},
            {"type": "message_delta", "usage": {"output_tokens": 10}},
        ),
        (
            "gemini",
            {"candidates": [{"content": {"parts": [{"thought": True, "text": "secret"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "Я"}]}}]},
            {
                "candidates": [{"finishReason": "STOP"}],
                "usageMetadata": {"candidatesTokenCount": 7, "thoughtsTokenCount": 3},
            },
        ),
    ],
)
def test_arrival_of_first_complete_visible_event(wire, api, early, text, finish):
    raw = frame(text).replace(b"\n", b"\r\n")
    split = raw.index("Я".encode()) + 1
    wire.events = [
        (0.03, b": ping\n\n" + frame(early)),
        (0.04, raw[:split]),
        (0.06, raw[split:-2]),
        (0.08, raw[-2:]),
        (0.12, frame(text)),
        (0.50, frame(finish)),
    ]
    expected_body = b"".join(chunk for _, chunk in wire.events)
    assert wire.exchange(api).body == expected_body
    assert wire.observer.metrics() == {
        "headers_ms": 20,
        "ttft_ms": 80,
        "total_ms": 500,
        "output_tokens": 10,
        "tps": 20,
    }
    assert wire.body.get("stream_options") == ({"include_usage": True} if api == "chat" else None)
    assert wire.closed and wire.limits[0] > wire.limits[-1]


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_function_call_and_missing_usage(wire, api):
    wire.events = [(0.08, demo.streamed(api)["sse"].encode()), (0.25, b": ping\n\n")]
    wire.exchange(api, include_usage=False)
    assert "stream_options" not in wire.body
    assert wire.observer.metrics() == {
        "headers_ms": 20,
        "ttft_ms": 80,
        "total_ms": 250,
        "output_tokens": None,
        "tps": None,
    }


@pytest.mark.parametrize(
    "api,obj",
    [
        ("chat", {"usage": {"completion_tokens": 5}}),
        ("messages", {"usage": {"output_tokens": 5}}),
        ("responses", {"usage": {"output_tokens": 5}}),
        ("gemini", {"usageMetadata": {"candidatesTokenCount": 5}}),
    ],
)
def test_json_has_no_observable_first_token(wire, api, obj):
    wire.events = [(0.25, json.dumps(obj).encode())]
    wire.exchange(api, stream=False)
    assert "stream_options" not in wire.body
    assert wire.observer.metrics() == {
        "headers_ms": 20,
        "ttft_ms": None,
        "total_ms": 250,
        "output_tokens": 5,
        "tps": 20,
    }


@pytest.mark.parametrize("finished", [False, True])
def test_chat_usage_placeholder_only_counts_after_finish(wire, finished):
    placeholder = frame({"choices": [{"index": 0, "delta": {}}], "usage": {"completion_tokens": 9}})
    finish = frame({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    wire.events = [(0.25, finish + placeholder if finished else placeholder + finish)]
    wire.exchange("chat")
    assert wire.observer.metrics()["output_tokens"] == (9 if finished else None)


@pytest.mark.parametrize("count", [True, -1, 10.1, "7", 2**64])
def test_malformed_usage_never_invents_throughput(wire, count):
    wire.events = [(0.25, frame({"choices": [], "usage": {"completion_tokens": count}}))]
    wire.exchange("chat")
    assert wire.observer.metrics()["tps"] is wire.observer.metrics()["output_tokens"] is None


@pytest.mark.parametrize("status", [200, 429])
def test_bad_stream_remains_for_normal_validator(wire, status):
    wire.status = status
    raw = b"data: {\xff}\n\n" + frame({"choices": [], "usage": {}}) + b"data: [DONE]\n\n"
    wire.events = [(0.2, raw)]
    assert wire.exchange("chat") == core.Reply(status, wire.mime, raw)
    assert wire.observer.metrics()["ttft_ms"] is wire.observer.metrics()["output_tokens"] is None


def test_timeout_not_extended_by_keepalives(wire):
    wire.events = [(0.03, b": ping\n\n"), (0.09, b": ping\n\n"), (0.11, b": ping\n\n")]
    with pytest.raises(TimeoutError):
        wire.exchange("chat", timeout=0.1)
    assert wire.closed and wire.timeout == 0.1
    assert wire.limits[-1] == pytest.approx(0.01)
    assert wire.observer.metrics()["ttft_ms"] is None
    assert wire.observer.metrics()["total_ms"] == 110


def test_http_exception_preserves_only_available_measurements(wire):
    wire.error = True
    with pytest.raises(OSError):
        wire.exchange("chat")
    assert wire.closed
    assert wire.observer.metrics() == dict(timing.Timing().metrics(), total_ms=20)


def test_failure_midstream(wire):
    wire.events = [(0.1, frame({"choices": [{"delta": {"content": "test"}}]})), (0.2, OSError())]
    with pytest.raises(OSError):
        wire.exchange("chat")
    assert wire.closed
    assert wire.observer.metrics()["ttft_ms"] == 100
    assert wire.observer.metrics()["total_ms"] == 200


def test_chunked_response_limit(wire, monkeypatch):
    monkeypatch.setattr(live, "MAX_BYTES", 10)
    wire.events = [(0.1, b"01234"), (0.2, b"56789"), (0.3, b"0")]
    with pytest.raises(ValueError, match="response too large"):
        wire.exchange("chat")
    assert wire.closed


@pytest.mark.parametrize("extra", [0, 7])
def test_real_httpresponse_connection_close_with_declared_length(wire, monkeypatch, extra):
    """Keep the real stdlib read1/close paths, replacing only the underlying socket."""
    data = b'{"usage":{"completion_tokens":9}}'
    fp = io.BytesIO(
        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(data) + extra}\r\n\r\n".encode()
        + data
    )

    def settimeout(seconds):
        assert not fp.closed, "socket was already released by HTTPResponse.read1"

    class Connection(http.client.HTTPConnection):
        def connect(self):
            self.sock = SimpleNamespace(
                sendall=lambda data: None,
                settimeout=settimeout,
                makefile=lambda mode: fp,
                close=lambda: None,
            )

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    if extra:
        with pytest.raises(http.client.IncompleteRead) as caught:
            wire.exchange("chat", stream=False)
        assert caught.value.expected == extra and caught.value.partial == b""
        assert wire.observer.metrics()["output_tokens"] is None
    else:
        assert wire.exchange("chat", stream=False).body == data
        assert wire.observer.metrics()["output_tokens"] == 9
    assert fp.closed


@pytest.mark.parametrize("buffered", [True, False])
def test_stream_rate_ignores_reasoning_and_trailing_usage_time(wire, buffered):
    first = frame({"choices": [{"delta": {"content": "first"}}]})
    last = frame({"choices": [{"delta": {"content": "last"}}]})
    usage = {"completion_tokens": 61, "completion_tokens_details": {"reasoning_tokens": 20}}
    wire.events = [
        (0.1, first),
        (0.1 if buffered else 0.6, last),
        (0.9, frame({"choices": [], "usage": usage})),
    ]
    wire.exchange("chat")
    assert wire.observer.stream_rate() == (None if buffered else 80)
    assert wire.observer.metrics()["output_tokens"] == 61


def test_debug_logging_disabled_with_httpclient_global_debug(wire, monkeypatch):
    cls = http.client.HTTPSConnection
    monkeypatch.setattr(cls, "debuglevel", 1, raising=False)
    request = cls.request

    def checked(self, *args, **kwargs):
        assert self.debuglevel == 0
        request(self, *args, **kwargs)

    monkeypatch.setattr(cls, "request", checked)
    wire.exchange("chat")
    assert wire.closed


@pytest.mark.parametrize("reasoning,expected", [("hidden", None), (None, 100)])
def test_mixed_chat_delta_does_not_inflate_visible_rate(wire, reasoning, expected):
    first = frame({"choices": [{"delta": {"content": "first", "reasoning_content": reasoning}}]})
    last = frame({"choices": [{"delta": {"content": "last"}}]})
    usage = {"completion_tokens": 51}
    wire.events = [(0.1, first), (0.6, last), (0.9, frame({"choices": [], "usage": usage}))]
    wire.exchange("chat")
    assert wire.observer.stream_rate() == expected


def test_reasoning_only_revealed_at_responses_completion(wire):
    output = {"output": [{"type": "reasoning"}], "usage": {"output_tokens": 220}}
    wire.events = [
        (0.1, frame({"type": "response.output_text.delta", "delta": "one"})),
        (0.6, frame({"type": "response.output_text.delta", "delta": "two"})),
        (0.9, frame({"type": "response.completed", "response": output})),
    ]
    wire.exchange("responses")
    assert wire.observer.tokens == 220
    assert wire.observer.stream_rate() is None
