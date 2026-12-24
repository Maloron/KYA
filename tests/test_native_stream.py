import json

import pytest

from kya import contract
from kya.native_stream import assemble_native

MIME = "text/event-stream; charset=utf-8"
ARGS = {"order_id": "T-42", "options": {"delivery": "pickup"}}
RECEIPT = "test1234"


def stream(frames):
    return "".join(f"data: {json.dumps(frame)}\r\n\r\n" for frame in frames)


def responses():
    args = json.dumps(ARGS)
    call = {
        "type": "function_call",
        "name": "lookup_order",
        "call_id": "call",
        "id": "item",
        "arguments": args,
    }
    reasoning = {"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "synthetic"}
    reply = {"id": "res", "status": "completed", "output": [reasoning, call]}
    address = {"item_id": "item", "output_index": 1}
    return [
        {"type": "response.created", "response": {"id": "res", "status": "in_progress"}},
        {"type": "response.output_item.added", "output_index": 1, "item": dict(call, arguments="")},
        {"type": "response.function_call_arguments.delta", **address, "delta": args[:7]},
        {"type": "response.function_call_arguments.delta", **address, "delta": args[7:]},
        {"type": "response.function_call_arguments.done", **address, "arguments": args},
        {"type": "response.output_item.done", "output_index": 1, "item": dict(call)},
        {"type": "response.completed", "response": reply},
    ]


def gemini():
    thought = {"thought": True, "text": "test", "thoughtSignature": "synthetic"}
    call = {"functionCall": {"name": "lookup_order", "args": ARGS, "id": "f"}, "thoughtSignature": "sig"}
    return [
        {"responseId": "r", "candidates": [{"content": {"role": "model", "parts": [thought]}}]},
        {"responseId": "r", "candidates": [{"content": {"parts": [call]}}]},
        {"candidates": [{"finishReason": "STOP"}]},
    ]


def test_responses_retains_reasoning_and_binds_call_id():
    frames = responses()
    reply = assemble_native("responses", MIME, stream(frames))
    req = contract.followup("responses", contract.start("responses", "test"), reply, RECEIPT)
    assert req["input"][1:-1] == frames[-1]["response"]["output"]
    assert req["input"][-1] == {"type": "function_call_output", "call_id": "call", "output": RECEIPT}


def test_responses_checks_text_against_completed():
    part = {"type": "output_text", "text": RECEIPT}
    item = {"type": "message", "id": "m", "role": "assistant", "content": [part]}
    address = {"output_index": 0, "content_index": 0, "item_id": "m"}
    frames = [
        {"type": "response.content_part.added", **address, "part": dict(part, text="")},
        {"type": "response.output_text.delta", **address, "delta": RECEIPT},
        {"type": "response.output_text.done", **address, "text": RECEIPT},
        {"type": "response.content_part.done", **address, "part": part},
        {"type": "response.completed", "response": {"status": "completed", "output": [item]}},
    ]
    for data in (frames, frames[-1:]):
        contract.finish("responses", assemble_native("responses", MIME, stream(data)), RECEIPT)
    frames[1]["delta"] = "other"
    with pytest.raises(ValueError):
        assemble_native("responses", MIME, stream(frames))


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"type": "response.failed"}),
        (2, {"response_id": "other"}),
        (2, {"item_id": "call"}),
        (2, {"output_index": 0}),
        (3, {"delta": "{}"}),
        (4, {"call_id": "item"}),
        (4, {"name": "other"}),
        (4, {"arguments": "{}"}),
        (6, {"type": "response.incomplete"}),
    ],
)
def test_responses_rejects_mixed_and_conflicting_events(index, change):
    frames = responses()
    frames[index].update(change)
    with pytest.raises(ValueError):
        assemble_native("responses", MIME, stream(frames))


def test_responses_rejects_bad_snapshot_even_without_deltas():
    reply = responses()[-1]["response"]
    call = reply["output"][1]
    for data in (
        dict(reply, error={"message": "discard"}),
        dict(reply, incomplete_details={"reason": "max_output_tokens"}),
        dict(reply, status="incomplete"),
        dict(reply, output=[call, call]),
        dict(reply, output=[dict(call, call_id="")]),
        dict(reply, output=[dict(call, arguments="{")]),
    ):
        with pytest.raises(ValueError):
            assemble_native("responses", MIME, stream([{"type": "response.completed", "response": data}]))


@pytest.mark.parametrize("with_id", [False, True])
def test_gemini_retains_signatures_order_and_optional_id(with_id):
    frames = gemini()
    parts = [e["candidates"][0]["content"]["parts"][0] for e in frames[:2]]
    if not with_id:
        del parts[1]["functionCall"]["id"]
    reply = assemble_native("gemini", MIME, stream(frames))
    req = contract.followup("gemini", contract.start("gemini", "test"), reply, RECEIPT)
    assert req["contents"][-2] == {"role": "model", "parts": parts}
    result = req["contents"][-1]["parts"][0]["functionResponse"]
    assert result["id"] == "f" if with_id else "id" not in result


def test_gemini_tool_replay_skips_only_bare_empty_sse_text():
    frames = gemini()
    thought, call = [e["candidates"][0]["content"]["parts"][0] for e in frames[:2]]
    retained = [
        {"text": " "},
        {"text": "", "thoughtSignature": "signed"},
        {"text": "", "thought": True},
        {"text": "", "thought": False},
    ]
    frames[-1]["candidates"][0]["content"] = {"parts": [{"text": ""}, *retained]}
    reply = assemble_native("gemini", MIME, stream(frames))
    req = contract.followup("gemini", contract.start("gemini", "test"), reply, RECEIPT)
    assert req["contents"][1]["parts"] == [thought, call, *retained]
    assert req["contents"][2]["parts"][0]["functionResponse"]["id"] == "f"


def test_gemini_text_only_stream_keeps_empty_text():
    frames = gemini()
    parts = [{"text": RECEIPT}, {"text": ""}]
    frames[1]["candidates"][0]["content"]["parts"] = parts
    reply = assemble_native("gemini", MIME, stream(frames))
    assert reply["candidates"][0]["content"]["parts"][-2:] == parts


def test_gemini_json_tool_replay_keeps_empty_text():
    call = gemini()[1]["candidates"][0]["content"]["parts"][0]
    content = {"role": "model", "parts": [call, {"text": ""}]}
    reply = {"candidates": [{"finishReason": "STOP", "content": content}]}
    req = contract.followup("gemini", contract.start("gemini", "test"), reply, RECEIPT)
    assert req["contents"][1]["parts"] == [call, {"text": ""}]


@pytest.mark.parametrize(
    "part", [{}, {"text": None}, {"thoughtSignature": "sig"}, {"text": "", "thought": 0}]
)
def test_gemini_tool_stream_still_rejects_malformed_parts(part):
    frames = gemini()
    frames[-1]["candidates"][0]["content"] = {"parts": [part]}
    with pytest.raises(ValueError):
        assemble_native("gemini", MIME, stream(frames))


def test_gemini_text_in_multiple_chunks_ignores_thoughts():
    frames = gemini()
    frames[1]["candidates"][0]["content"]["parts"] = [{"text": "test"}]
    frames[2]["candidates"][0]["content"] = {"parts": [{"text": "1234", "thoughtSignature": "sig"}]}
    reply = assemble_native("gemini", MIME, stream(frames))
    contract.finish("gemini", reply, RECEIPT)
    assert reply["candidates"][0]["content"]["parts"][-1]["thoughtSignature"] == "sig"


def test_gemini_rejects_mixed_candidates_blocks_and_multiple_calls():
    first, call, stop = gemini()
    for bad in (
        [first, dict(call, responseId="other"), stop],
        [first, call, call, stop],
        [first, call, {"candidates": [{"finishReason": "MAX_TOKENS"}]}],
        [first, call, {"candidates": [{"index": 1, "finishReason": "STOP"}]}],
        [first, call, {"candidates": stop["candidates"] * 2}],
        [first, call, dict(stop, promptFeedback={"blockReason": "SAFETY"})],
        [first, call, stop, call],
        [first, stop],
    ):
        with pytest.raises(ValueError):
            assemble_native("gemini", MIME, stream(bad))


@pytest.mark.parametrize("extra", [{"partialArgs": []}, {"willContinue": True}, {"args": "{}"}])
def test_gemini_requires_a_complete_object_for_a_call(extra):
    frames = gemini()
    frames[1]["candidates"][0]["content"]["parts"][0]["functionCall"].update(extra)
    with pytest.raises(ValueError):
        assemble_native("gemini", MIME, stream(frames))


@pytest.mark.parametrize("api,frames", [("responses", responses()), ("gemini", gemini())])
def test_native_rejects_framing_errors_and_redacts_payloads(api, frames):
    valid = stream(frames)
    with pytest.raises(ValueError):
        assemble_native(api, "application/json", valid)
    error = stream([{"error": {"message": "discard"}}])
    for bad in ("", stream(frames[:-1]), valid.rstrip(), error + valid, valid + error, valid + valid):
        with pytest.raises(ValueError) as exc:
            assemble_native(api, MIME, bad)
        assert "discard" not in str(exc.value)
