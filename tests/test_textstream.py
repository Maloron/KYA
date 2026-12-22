import json

import pytest

from kya.contract import finish
from kya.textstream import assemble_text

MIME = "text/event-stream; charset=utf-8"


def chunk(content=None, stop=None):
    return {"id": "m", "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": stop}]}


CHAT = [chunk("recv"), chunk("1234"), chunk(stop="stop"), {"choices": [], "usage": {}}, "[DONE]"]
MESSAGES = [
    {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "recv"}},
    {"type": "ping"},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "1234"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
    {"type": "message_stop"},
]


def body(events):
    return "".join("data: " + (e if isinstance(e, str) else json.dumps(e)) + "\n\n" for e in events)


@pytest.mark.parametrize("api,events", [("chat", CHAT), ("messages", MESSAGES)])
def test_text_reply_requires_complete_stream_and_no_late_error(api, events):
    stream = body(events)
    finish(api, assemble_text(api, MIME, stream), "recv1234")
    error = {"type": "error", "error": {"message": "discard"}}
    for bad in (events[:-1], events + events, events + [error], [*events[:-1], error, events[-1]]):
        with pytest.raises(ValueError, match="^Invalid or incomplete text stream$"):
            assemble_text(api, MIME, body(bad))
    with pytest.raises(ValueError):
        assemble_text(api, "application/json", stream)


def test_chat_rejects_mixed_outputs_wrong_id_and_missing_stop():
    mixed = chunk("recv")
    mixed["choices"][0]["delta"]["tool_calls"] = [{"id": "discard"}]
    for bad in ([mixed, *CHAT[1:]], [dict(CHAT[0], id="other"), *CHAT[1:]], [*CHAT[:2], "[DONE]"]):
        with pytest.raises(ValueError):
            assemble_text("chat", MIME, body(bad))


def test_messages_rejects_mixed_blocks_wrong_index_and_missing_stop():
    tool = dict(MESSAGES[1], index=1, content_block={"type": "tool_use"})
    for bad in (
        [*MESSAGES[:5], tool, *MESSAGES[5:]],
        [*MESSAGES[:3], dict(MESSAGES[3], index=1), *MESSAGES[4:]],
        [*MESSAGES[:4], *MESSAGES[5:]],
        [*MESSAGES[:5], MESSAGES[-1]],
    ):
        with pytest.raises(ValueError):
            assemble_text("messages", MIME, body(bad))


def test_messages_signed_thinking_is_separate_from_visible_text():
    thinking = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "test"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig"},
        },
        {"type": "content_block_stop", "index": 0},
    ]
    answer = [dict(e, index=1) if "index" in e else e for e in MESSAGES[1:]]
    good = [MESSAGES[0], *thinking, *answer]
    reply = assemble_text("messages", MIME, body(good))
    finish("messages", reply, "recv1234")
    assert reply["content"][0]["signature"] == "sig"
    for bad in (good[:3] + good[4:], good[:4] + [thinking[1]] + good[4:]):
        with pytest.raises(ValueError):
            assemble_text("messages", MIME, body(bad))
