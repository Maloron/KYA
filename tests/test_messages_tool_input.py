"""Messages tool starts are reported independently of the two-turn result."""

import json

import pytest
from test_extended import probe
from test_parallel_stream import _frames as parallel_frames

from kya import Reply, contract, demo, parallel
from kya.stream import _events

CASES = ("tool.sse", "parallel.sse")


def _first(name):
    if name == "parallel.sse":
        frames = parallel_frames("messages")
    else:
        frames = list(_events(demo.streamed("messages")["sse"]))
    tools = [f for f in frames if f.get("content_block", {}).get("type") == "tool_use"]
    return frames, tools


def _run(name, frames, second=demo.transport):
    def peer(req):
        if req.turn == 2:
            return second(req)
        return Reply(200, "text/event-stream", demo._sse("messages", frames)["sse"])

    return probe("messages", name, peer)


@pytest.mark.parametrize("name", [*CASES, "refs.sse"])
def test_missing_input_does_not_hide_terminal_quota(name):
    frames, tools = _first(name)
    del tools[0]["content_block"]["input"]
    error = {"type": "error", "error": {"type": "rate_limit_error", "message": "test"}}
    row = _run(name, [*frames[:-2], error])
    assert (row["status"], row["reason"], row["calls"], row["tool_input_format"]) == (
        "FAIL",
        "upstream_quota",
        1,
        "missing",
    )


@pytest.mark.parametrize(
    "name,missing",
    [("tool.sse", ()), ("tool.sse", (0,)), ("refs.sse", (0,))]
    + [("parallel.sse", missing) for missing in ((), (0,), (1,), (0, 1))],
)
def test_replays_only_reconstructed_arguments(name, missing):
    frames, tools = _first(name)
    for i in missing:
        del tools[i]["content_block"]["input"]
    if len(tools) == 2:
        # Interleave blocks and close the second first.
        a, b = ([f for f in frames if f.get("index") == t["index"]] for t in tools)
        frames = [*frames[: frames.index(tools[0])], *a[:2], *b, *a[2:], *frames[-2:]]
    history = []

    def capture(req):
        history.append(req.body["messages"][-2]["content"])
        return demo.transport(req)

    row = _run(name, frames, capture)
    expected = parallel._demo_first if name == "parallel.sse" else demo.first
    assert history == [expected("messages")["content"]]
    assert (row["status"], row["reason"], row["calls"]) == ("PASS", None, 2)
    assert row["tool_input_format"] == ("missing" if missing else "object")


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("value", [None, "", [], False])
def test_explicit_non_object_is_never_repaired(name, value):
    frames, tools = _first(name)
    if len(tools) == 2:
        del tools[0]["content_block"]["input"]
    tools[-1]["content_block"]["input"] = value
    row = _run(name, frames)
    assert row["tool_input_format"] == "invalid"
    assert (row["status"], row["reason"], row["calls"]) == ("FAIL", "invalid_stream", 1)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "raw,reason",
    [
        (None, "invalid_stream"),
        ("", "invalid_stream"),
        ("{", "invalid_stream"),
        ("[]", "invalid_stream"),
        ("{}", "invalid_arguments"),
        (json.dumps({**contract.ORDER, "order_id": "discard"}), "wrong_order"),
    ],
)
def test_each_missing_input_needs_valid_deltas(name, raw, reason):
    frames, tools = _first(name)
    start = tools[-1]
    del start["content_block"]["input"]
    parts = [f for f in frames if f.get("index") == start["index"] and f["type"] == "content_block_delta"]
    for part in parts:
        frames.remove(part)
    if raw is not None:
        parts[0]["delta"]["partial_json"] = raw
        frames.insert(frames.index(start) + 1, parts[0])
    row = _run(name, frames)
    assert row["tool_input_format"] == "missing"
    assert (row["status"], row["reason"], row["calls"]) == ("FAIL", reason, 1)
    assert "discard" not in json.dumps(row)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("unavailable", [True, False])
def test_missing_input_cannot_mask_failed_second_turn(name, unavailable):
    frames, tools = _first(name)
    del tools[0]["content_block"]["input"]
    wrong = demo._text("messages", "discard", True)
    reply = (
        Reply(429, "application/json", "{}")
        if unavailable
        else Reply(200, wrong["content_type"], wrong["sse"])
    )
    row = _run(name, frames, lambda _: reply)
    assert row["tool_input_format"] == "missing"
    expected = ("INCONCLUSIVE", "http_unavailable") if unavailable else ("FAIL", "wrong_receipt")
    assert (row["status"], row["reason"]) == expected and row["calls"] == 2
    assert "discard" not in json.dumps(row)


@pytest.mark.parametrize("name", CASES)
def test_missing_tool_start_is_not_a_missing_input(name):
    frames, tools = _first(name)
    row = _run(name, frames[: frames.index(tools[0])])
    assert row["status"] == "FAIL" and "tool_input_format" not in row


@pytest.mark.parametrize("duplicate", [True, False])
def test_missing_input_cannot_mask_duplicate_or_crossed_tool_ids(duplicate):
    frames, (first, second) = _first("parallel.sse")
    del first["content_block"]["input"]
    if duplicate:
        second["content_block"]["id"] = first["content_block"]["id"]
    else:
        frames[frames.index(first) + 1]["delta"]["id"] = second["content_block"]["id"]
    row = _run("parallel.sse", frames)
    assert row["tool_input_format"] == "missing"
    assert (row["status"], row["reason"], row["calls"]) == ("FAIL", "invalid_stream", 1)


@pytest.mark.parametrize("stop,reason", [("tool_use", "bad_finish"), ("end_turn", "unexpected_output")])
def test_structured_json_rejects_an_unsolicited_tool_even_with_the_expected_value(stop, reason):
    body = dict(demo.first("messages"), stop_reason=stop)
    row = probe("messages", "structured.json", lambda _: Reply(200, "application/json", json.dumps(body)))
    assert (row["status"], row["reason"], row["calls"]) == ("FAIL", reason, 1)
    assert "tool_input_format" not in row
