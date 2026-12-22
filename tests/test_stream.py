import json

import pytest

from kya.stream import assemble

MIME = "text/event-stream"
ARGUMENTS = '{"ticket":{"id":12}}'


def frame(obj):
    event = f"event: {obj['type']}\n" if "type" in obj else ""
    return event + "data: " + json.dumps(obj) + "\n\n"


def messages():
    return [
        {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "name": "submit",
                "input": {},
                "id": "a",
            },
        },
        *[
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": s,
                },
            }
            for s in (ARGUMENTS[:8], ARGUMENTS[8:])
        ],
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]


def chunk(call=None, finish=None):
    delta = {} if call is None else {"tool_calls": [{"index": 0, **call}]}
    return {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def chat():
    return [
        chunk({"id": "a", "type": "function", "function": {"name": "submit", "arguments": ARGUMENTS[:5]}}),
        chunk({"function": {"arguments": ARGUMENTS[5:]}}),
        chunk(finish="tool_calls"),
        {"id": "m", "choices": [], "usage": {}},
    ]


def stream(api, events):
    return "".join(map(frame, events)) + ("data: [DONE]\n\n" if api == "chat" else "")


def test_messages_skips_ping_and_uses_actual_tool_block_index():
    events = messages()
    delta = {"type": "text_delta", "text": "Hi"}
    events.insert(2, {"type": "content_block_delta", "index": 0, "delta": delta})
    body = frame({"type": "ping"}) + stream("messages", events)
    assert assemble("messages", MIME + "; charset=utf-8", body.replace("\n", "\r\n")) == {
        "role": "assistant",
        "stop_reason": "tool_use",
        "content": [
            {"type": "text", "text": "Hi"},
            {"id": "a", "type": "tool_use", "name": "submit", "input": json.loads(ARGUMENTS)},
        ],
    }


def test_messages_retains_signed_thinking_and_rejects_bad_deltas():
    events = messages()
    events[1]["content_block"] = {"type": "thinking", "thinking": ""}
    events[2:2] = [
        {"type": "content_block_delta", "index": 0, "delta": {"type": f"{key}_delta", key: value}}
        for key, value in (("thinking", "a"), ("thinking", "b"), ("signature", "sig"))
    ]
    reply = assemble("messages", MIME, stream("messages", events))
    assert reply["content"][0] == {"type": "thinking", "thinking": "ab", "signature": "sig"}
    unknown = dict(events[1], content_block={"type": "bad"})
    wrong_id = dict(events[4], message_id="other")
    for bad in (
        events[:4] + events[5:],
        events[:1] + [unknown] + events[2:],
        events[:4] + [wrong_id] + events[5:],
    ):
        with pytest.raises(ValueError):
            assemble("messages", MIME, stream("messages", bad))


def test_chat_multiline_sse_with_usage_trailer():
    events = chat()
    for event, text in zip(events, ["a", "b"]):
        event["choices"][0]["delta"]["content"] = text
    body = ": heartbeat\n\n" + stream("chat", events).replace(', "choices"', ',\ndata: "choices"')
    call = {"id": "a", "type": "function", "function": {"name": "submit", "arguments": ARGUMENTS}}
    assert assemble("chat", MIME, body) == {
        "choices": [
            {
                "message": {"role": "assistant", "content": "ab", "tool_calls": [call]},
                "finish_reason": "tool_calls",
            }
        ]
    }


@pytest.mark.parametrize("api,events", [("messages", messages()), ("chat", chat())])
def test_requires_mime_terminal_event_and_valid_frames(api, events):
    body = stream(api, events)
    with pytest.raises(ValueError):
        assemble(api, "application/vnd.amazon.eventstream", body)
    error = frame({"type": "error", "error": {"message": "discard"}})
    for bad in (
        body.rstrip(),
        body.rsplit("\n\n", 2)[0] + "\n\n",
        error + body,
        body + error,
        "data: discard\n\n" + body,
        body + body,
        "data: []\n\n",
    ):
        with pytest.raises(ValueError) as exc:
            assemble(api, MIME, bad)
        assert "discard" not in str(exc.value)


def test_messages_rejects_reordering_wrong_block_and_bad_arguments():
    events = messages()
    for bad in (
        events[1:],
        events[:6] + events[7:],
        events[:4] + events[5:],
        events[:4] + [dict(events[4], index=0)] + events[5:],
    ):
        with pytest.raises(ValueError):
            assemble("messages", MIME, stream("messages", bad))


@pytest.mark.parametrize(
    "change",
    [
        {"index": 1},
        {"id": "other"},
        {"function": {"arguments": "discard"}},
        {"function": {"name": "other"}},
        {"type": "other"},
    ],
)
def test_chat_rejects_mixed_calls_and_malformed_arguments(change):
    events = chat()
    events[1]["choices"][0]["delta"]["tool_calls"][0].update(change)
    with pytest.raises(ValueError):
        assemble("chat", MIME, stream("chat", events))


def test_chat_rejects_wrong_response_id_or_missing_finish():
    events = chat()
    for bad in (events[:2], events[1:], [events[0], dict(events[1], id="other"), *events[2:]]):
        with pytest.raises(ValueError):
            assemble("chat", MIME, stream("chat", bad))
