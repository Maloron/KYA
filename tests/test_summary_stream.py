from copy import deepcopy

import pytest

from kya import contract, demo, parallel


def _frames():
    part = {"type": "summary_text", "text": "synthetic"}
    reasoning = {"type": "reasoning", "id": "a", "summary": [part]}
    reply = demo._text("responses", "64", False)
    reply["output"].insert(0, reasoning)
    address = {"item_id": "a", "output_index": 0, "summary_index": 0}
    return [
        {"type": "response.output_item.added", "output_index": 0, "item": dict(reasoning, summary=[])},
        {"type": "response.reasoning_summary_part.added", **address, "part": dict(part, text="")},
        {"type": "response.reasoning_summary_text.delta", **address, "delta": "syn"},
        {"type": "response.reasoning_summary_text.delta", **address, "delta": "thetic"},
        {"type": "response.reasoning_summary_text.done", **address, "text": "synthetic"},
        {"type": "response.reasoning_summary_part.done", **address, "part": dict(part)},
        {"type": "response.output_item.done", "output_index": 0, "item": deepcopy(reasoning)},
        {"type": "response.completed", "response": reply},
    ]


def _decode(frames, tool=False):
    return contract.decode("responses", demo._sse("responses", frames), tool=tool, parallel=tool)


def test_summary_and_answer_have_separate_fragments():
    reply = _decode(_frames())
    contract.finish("responses", reply, "64")
    assert reply["output"][0]["summary"][0]["text"] == "synthetic"


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"item": {"type": "reasoning", "id": "a", "summary": [{"text": "wrong"}]}}),
        (1, {"part": {"type": "incorrect", "text": ""}}),
        (2, {"item_id": "msg_2"}),
        (2, {"summary_index": False}),
        (2, {"summary_index": -1}),
        (3, {"delta": "other"}),
        (4, {"text": "wrong"}),
        (5, {"part": {"type": "summary_text", "text": "other"}}),
        (6, {"item": {"type": "reasoning", "id": "a", "summary": []}}),
    ],
)
def test_inconsistent_summary_rejected(index, change):
    frames = _frames()
    frames[index].update(change)
    with pytest.raises(contract.Violation, match="invalid_stream"):
        _decode(frames)


@pytest.mark.parametrize("index", [0, 1, 4, 5, 6])
def test_duplicate_lifecycle_event_rejected(index):
    frames = _frames()
    frames.insert(index, frames[index])
    with pytest.raises(contract.Violation, match="invalid_stream"):
        _decode(frames)


def test_parallel_item_left_open_even_with_final_snapshot():
    frames = list(parallel._demo_frames("responses", parallel._demo_first("responses")))
    frames = [f for f in frames if f["type"] != "response.output_item.done"]
    with pytest.raises(contract.Violation, match="invalid_stream"):
        _decode(frames, tool=True)


@pytest.mark.parametrize("index", [1, 4, 5, 6])
def test_started_summary_must_finish(index):
    frames = _frames()
    del frames[index]
    with pytest.raises(contract.Violation, match="invalid_stream"):
        _decode(frames)


@pytest.mark.parametrize(
    "patch", [{"content": [{"type": "refusal", "refusal": "test"}]}, {"status": "failed"}]
)
def test_message_refusal_or_failure_cannot_turn_into_success(patch):
    final = _frames()[-1]
    message = dict(final["response"]["output"][1], content=[])
    message.update(patch)
    added = {"type": "response.output_item.added", "output_index": 1, "item": message}
    with pytest.raises(contract.Violation, match="invalid_stream"):
        _decode([added, final])
