import json

import pytest

from kya import Reply, Scenario, Target, contract, demo, parallel, run_suite


def _run(api, *, first=None, interrupt=None):
    seen = []

    def peer(request):
        seen.append(request)
        if first is not None and request.turn == 1:
            data = demo._sse(api, first)
            reply = Reply(200, data["content_type"], data["sse"])
        else:
            reply = demo.transport(request)
        if request.turn == interrupt:
            return Reply(200, reply.content_type, reply.body.rstrip().rpartition("\n\n")[0] + "\n\n")
        return reply

    case = Scenario("parallel.sse", 2, parallel.check, stream=True)
    target = Target("local", api, "model")
    row = run_suite([target], {"local": peer}, max_calls=2, scenarios=[case])["rows"][0]
    return row, seen


def _frames(api):
    return list(parallel._demo_frames(api, parallel._demo_first(api)))


def _invalid(api, frames):
    row, seen = _run(api, first=frames)
    assert (row["status"], row["reason"], len(seen)) == ("FAIL", "invalid_stream", 1)
    assert "discard" not in json.dumps(row)


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("names", [("quote_delivery", "lookup_order"), ("lookup_order", "quote_delivery")])
def test_sse_round_trip_matches_json_history_and_binds_results_in_call_order(api, names, monkeypatch):
    monkeypatch.setattr(parallel, "_DEMO_IDS", dict(zip(names, ["id-B", "id-A"])))
    row, requests = _run(api)
    assert row["status"] == "PASS" and row["calls"] == 2
    assert all(r.stream and (r.body.get("stream") is (None if api == "gemini" else True)) for r in requests)
    initial, second = [r.body for r in requests]
    assert initial["tools"] == second["tools"]
    assert "tool_choice" not in second and "toolConfig" not in second
    original = parallel._demo_first(api)
    if api == "messages":
        assert second["messages"][1]["content"] == original["content"]
        ids = [r["tool_use_id"] for r in second["messages"][-1]["content"]]
    elif api == "chat":
        assert second["messages"][1] == original["choices"][0]["message"]
        ids = [r["tool_call_id"] for r in second["messages"][-2:]]
    elif api == "responses":
        assert second["store"] is False
        assert second["input"][1:-2] == original["output"]
        ids = [r["call_id"] for r in second["input"][-2:]]
    else:
        assert second["contents"][-2] == original["candidates"][0]["content"]
        ids = [r["functionResponse"]["id"] for r in second["contents"][-1]["parts"]]
    assert ids == ["id-B", "id-A"]


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("turn", (1, 2))
def test_interrupted_stream_on_either_turn(api, turn):
    row, seen = _run(api, interrupt=turn)
    assert (row["status"], row["reason"], len(seen)) == ("FAIL", "invalid_stream", turn)


@pytest.mark.parametrize("api", contract.APIS)
def test_single_and_parallel_do_not_accept_each_others_streams(api):
    with pytest.raises(contract.Violation, match="invalid_stream"):
        contract.decode(api, demo._sse(api, _frames(api)), tool=True)
    with pytest.raises(contract.Violation, match="invalid_stream"):
        contract.decode(api, demo.streamed(api), tool=True, parallel=True)


@pytest.mark.parametrize("api", contract.APIS)
def test_duplicate_ids_and_late_errors_are_not_replayed(api, monkeypatch):
    _invalid(api, [*_frames(api), {"error": {"message": "discard"}}])
    monkeypatch.setattr(parallel, "_DEMO_IDS", {"quote_delivery": "a", "lookup_order": "a"})
    _invalid(api, _frames(api))


def test_messages_interleaved_blocks_close_in_reverse_and_keep_signature():
    frames = _frames("messages")
    a, b = ([f for f in frames if f.get("index") == index] for index in (1, 2))
    mixed = [*frames[:5], *a[:2], *b, *a[2:], *frames[-2:]]
    row, seen = _run("messages", first=mixed)
    assert row["status"] == "PASS"
    assert seen[-1].body["messages"][1]["content"] == parallel._demo_first("messages")["content"]
    _invalid("messages", [f for f in mixed if f is not a[-1]])
    _invalid("messages", [*mixed[:-2], b[-1], *mixed[-2:]])
    a[1]["delta"]["id"] = b[0]["content_block"]["id"]
    _invalid("messages", mixed)


def test_chat_out_of_order_indices_in_separate_chunks_keep_declared_order_and_text():
    start, tail, stop = _frames("chat")
    first, second = start["choices"][0]["delta"]["tool_calls"]
    a, b = tail["choices"][0]["delta"]["tool_calls"]
    frames = [
        {"choices": [{"index": 0, "delta": {"tool_calls": [part], "content": text}}]}
        for part, text in zip((second, first, b, a), "text")
    ]
    row, seen = _run("chat", first=[*frames, stop])
    assert row["status"] == "PASS"
    message = seen[-1].body["messages"][1]
    assert message["content"] == "text"
    assert [t["id"] for t in message["tool_calls"]] == ["call_0", "call_1"]


@pytest.mark.parametrize("change", [{"index": 0}, {"index": 2}, {"index": True}, {"id": "call_0"}])
def test_chat_rejects_bad_address_in_a_batch(change):
    frames = _frames("chat")
    frames[1]["choices"][0]["delta"]["tool_calls"][0].update(change)
    _invalid("chat", frames)


@pytest.mark.parametrize("api", ["messages", "chat"])
def test_swapped_arguments_are_well_formed_but_fail_before_turn_two(api):
    frames = _frames(api)
    if api == "messages":
        key = "partial_json"
        a, b = [f["delta"] for f in frames if key in f.get("delta", {})][1::2]
    else:
        key = "arguments"
        a, b = [c["function"] for c in frames[1]["choices"][0]["delta"]["tool_calls"]]
    a[key], b[key] = b[key], a[key]
    row, seen = _run(api, first=frames)
    assert (row["status"], row["reason"], len(seen)) == ("FAIL", "wrong_order", 1)


@pytest.mark.parametrize(
    "change",
    [
        {"item_id": "item_0"},
        {"output_index": 1},
        {"call_id": "call_0"},
        {"name": "quote_delivery"},
        {"delta": "discard"},
    ],
)
def test_responses_rejects_crossed_and_conflicting_argument_fragments(change):
    frames = _frames("responses")
    delta = next(f for f in frames if f.get("output_index") == 2 and "delta" in f)
    delta.update(change)
    _invalid("responses", frames)


def test_responses_item_identity_is_separate_from_call_identity():
    final = _frames("responses")[-1]
    _, a, b = final["response"]["output"]
    b["id"] = a["id"]
    _invalid("responses", [final])


def test_responses_complete_snapshot_cannot_mask_missing_streamed_call():
    frames = _frames("responses")
    _invalid("responses", frames[-1:])
    _invalid("responses", [e for e in frames if e.get("output_index") != 2])
    for kind in (
        "output_item.added",
        "output_item.done",
        "function_call_arguments.delta",
        "function_call_arguments.done",
    ):
        _invalid("responses", [e for e in frames if e["type"] != "response." + kind])


def test_responses_initial_arguments_cannot_be_duplicated_by_deltas():
    frames = _frames("responses")
    item = frames[-1]["response"]["output"][1]
    frames[0]["item"]["arguments"] = item["arguments"]
    _invalid("responses", frames)
    whole = [e for e in frames if not (e.get("output_index") == 1 and "delta" in e)]
    assert _run("responses", first=whole)[0]["status"] == "PASS"


def test_responses_duplicate_done_and_delta_after_done():
    frames = _frames("responses")
    pos = next(i for i, f in enumerate(frames) if f["type"] == "response.function_call_arguments.done")
    for duplicate in (frames[pos], dict(frames[pos - 1], delta="")):
        _invalid("responses", [*frames[: pos + 1], duplicate, *frames[pos + 1 :]])
    frames.remove(next(f for f in frames if f["type"] == "response.output_item.done"))
    _invalid("responses", frames)


def test_responses_preserves_the_reasoning_summary_and_both_calls():
    frames = _frames("responses")
    output = frames[-1]["response"]["output"]
    output[0]["summary"] = [{"type": "summary_text", "text": "test"}]
    address = {"item_id": output[0]["id"], "output_index": 0, "summary_index": 0}
    frames.insert(1, {"type": "response.reasoning_summary_text.delta", **address, "delta": "test"})
    row, seen = _run("responses", first=frames)
    assert row["status"] == "PASS"
    assert seen[-1].body["input"][1:-2] == output
    frames[1]["delta"] = "discard"
    _invalid("responses", frames)


def test_gemini_empty_text_between_streamed_calls_keeps_both_calls_and_ids():
    first, second, stop = _frames("gemini")
    blank = {"candidates": [{"content": {"parts": [{"text": ""}]}}]}
    row, seen = _run("gemini", first=[first, blank, second, stop])
    assert row["status"] == "PASS"
    assert seen[-1].body["contents"][1] == parallel._demo_first("gemini")["candidates"][0]["content"]


def test_gemini_complete_parts_in_a_single_event_with_optional_ids_and_signed_thought():
    first = parallel._demo_first("gemini")
    content = first["candidates"][0]["content"]
    for part in content["parts"]:
        del part["functionCall"]["id"]
    content["parts"].insert(0, {"text": "test", "thought": True, "thoughtSignature": "abc"})
    row, seen = _run("gemini", first=[first])
    assert row["status"] == "PASS"
    history = seen[-1].body["contents"]
    assert history[-2] == content
    results = [r["functionResponse"] for r in history[-1]["parts"]]
    assert [r["name"] for r in results] == ["quote_delivery", "lookup_order"]
    assert all("id" not in r for r in results)
    content["parts"][1]["functionCall"]["willContinue"] = True
    _invalid("gemini", [first])
