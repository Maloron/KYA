"""Use the local text peer's actual SSE frames for accounting regressions."""

import pytest

from kya import billing, contract, demo, meter
from kya.economy import id_hash
from kya.stream import _events, litellm_stream
from kya.stream_usage import extract

CHAT = {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}
RESPONSES = {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13}
GEMINI = {
    "promptTokenCount": 9,
    "cachedContentTokenCount": 3,
    "candidatesTokenCount": 4,
    "thoughtsTokenCount": 2,
    "totalTokenCount": 15,
}


def frames(api):
    return [f for f in _events(demo._text(api, "KYA_OK", True)["sse"]) if f is not None]


def capture(api, events):
    reply = demo._sse(api, events)
    contract.finish(api, contract.decode(api, reply, tool=False), "KYA_OK")
    return extract(api, reply["sse"])


def invalid(api, obj):
    assert obj["usageMetadata" if api == "gemini" else "usage"] == []
    assert meter.normalize(api, obj, 128)["usage_status"] == "invalid"


@pytest.mark.parametrize("where", ["inline", "trailer", "both"])
def test_chat_one_billable_result_with_or_without_usage_trailer(where):
    events = frames("chat")
    events[0].update(id="m", usage=None)
    events[1]["usage"] = dict(CHAT, completion_tokens=1, total_tokens=10)
    if where != "trailer":
        events[-1]["usage"] = CHAT
    if where != "inline":
        events.append({"choices": [], "usage": CHAT})
    obj = capture("chat", events)
    assert obj == {"id": "m", "usage": CHAT}
    assert meter.normalize("chat", obj, 128)["output_tokens"] == 4


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize(
    "early,final",
    [
        ({"cached_read_tokens": 8}, {"cached_tokens": 0}),
        ({"cache_write_tokens": 7}, {"cached_write_tokens": 1}),
        ({"cached_tokens": 6}, {"cache_write_tokens": 6}),
        ({"cached_write_tokens": -10}, {}),
    ],
)
def test_cache_splits_cannot_conflict_across_events(api, early, final):
    events = frames(api)
    if api == "chat":
        events[0]["usage"] = {"prompt_tokens_details": early}
        events[-1]["usage"] = dict(CHAT, prompt_tokens_details=final)
    else:
        opening = {"status": "in_progress", "usage": {"input_tokens_details": early}}
        events.insert(0, {"type": "response.in_progress", "response": opening})
        events[-1]["response"]["usage"] = dict(RESPONSES, input_tokens_details=final)
    invalid(api, capture(api, events))


def test_litellm_placeholder_already_normalized_by_caller():
    events = [dict(f, id="m") for f in frames("chat")]
    events.append({"id": "m", "choices": [{"index": 0, "delta": {}}], "usage": CHAT})
    raw, notes = litellm_stream("chat", demo._sse("chat", events)["sse"])
    assert notes == ["chat_usage_placeholder"]
    assert extract("chat", raw) == {"id": "m", "usage": CHAT}


@pytest.mark.parametrize("bad", [True, 4.0, -1, 5, "1"])
def test_chat_interim_invalid_or_decreasing_counts_survive_a_correct_trailer(bad):
    events = frames("chat")
    events[0]["usage"] = {"output_tokens": bad}
    events.append({"choices": [], "usage": CHAT, "id": "late"})
    obj = capture("chat", events)
    invalid("chat", obj)
    assert obj["id"] == "late"


def test_chat_two_distinct_final_snapshots_cannot_be_cumulative():
    events = frames("chat")
    events[-1]["usage"] = CHAT
    events.append({"choices": [], "usage": dict(CHAT, completion_tokens=5, total_tokens=14)})
    invalid("chat", extract("chat", demo._sse("chat", events)["sse"]))


def test_visible_count_cannot_decrease_despite_growing_total_and_reasoning():
    events = frames("chat")
    events[0]["usage"] = dict(
        CHAT, completion_tokens=3, total_tokens=12, completion_tokens_details={"reasoning_tokens": 0}
    )
    events[-1]["usage"] = dict(CHAT, completion_tokens_details={"reasoning_tokens": 2})
    invalid("chat", capture("chat", events))


def test_hidden_and_visible_counts_cannot_exceed_final_output_across_sparse_frames():
    events = frames("chat")
    events[0]["usage"] = {"completion_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 0}}
    events[1]["usage"] = {"completion_tokens_details": {"reasoning_tokens": 2}}
    events[-1]["usage"] = CHAT
    invalid("chat", capture("chat", events))


@pytest.mark.parametrize("extra", [{}, {"toolUsePromptTokenCount": 0}, {"thoughtsTokenCount": 1}])
def test_gemini_unreported_hidden_and_tool_sum_cannot_decrease(extra):
    first, last = gemini_events()
    first["usageMetadata"].pop("thoughtsTokenCount")
    middle = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "_"}]}}],
        "usageMetadata": dict(first["usageMetadata"], candidatesTokenCount=3, totalTokenCount=13),
    }
    last["candidates"][0]["content"]["parts"][0]["text"] = "OK"
    middle["usageMetadata"].update(extra)
    invalid("gemini", capture("gemini", [first, middle, last]))


@pytest.mark.parametrize(
    "early",
    [
        {"input_tokens_details": {"cached_tokens": 10}},
        {"completion_tokens_details": {"reasoning_tokens": 4}},
        {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 11},
        {"prompt_tokens": 9, "total_tokens": 8},
        {"completion_tokens": 2, "total_tokens": 1},
        {"completion_tokens": 2, "total_tokens": 12},
        {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 2}},
    ],
)
def test_missing_final_splits_cannot_hide_impossible_partial_counts(early):
    events = frames("chat")
    events[0]["usage"] = early
    events[-1]["usage"] = CHAT
    invalid("chat", capture("chat", events))


def test_prior_total_cannot_exceed_a_later_subtotal_even_if_terminal_usage_is_valid():
    events = frames("chat")
    events[0]["usage"] = {"total_tokens": 12}
    events[1]["usage"] = {"prompt_tokens": 9, "completion_tokens": 2}
    events[-1]["usage"] = CHAT
    invalid("chat", capture("chat", events))


def test_responses_only_completed_snapshot_and_response_id():
    events = frames("responses")
    events.insert(0, {"type": "response.created", "response": {"id": "r", "status": "in_progress"}})
    events[1]["response_id"] = "r"
    events[-1]["response"].update(id="r", usage=RESPONSES)
    obj = capture("responses", events)
    assert obj == {"id": "r", "usage": RESPONSES}
    assert id_hash(obj["id"]) == id_hash("r")
    events[0]["response"]["usage"] = {"prompt_tokens": 10}
    invalid("responses", capture("responses", events))


@pytest.mark.parametrize("total", [8, 9, 10])
def test_responses_early_partial_total_must_allow_the_fixed_input(total):
    events = frames("responses")
    early = {"status": "in_progress", "usage": {"total_tokens": total}}
    events.insert(0, {"type": "response.in_progress", "response": early})
    events[-1]["response"]["usage"] = RESPONSES
    obj = capture("responses", events)
    if total < RESPONSES["input_tokens"]:
        invalid("responses", obj)
    else:
        assert obj["usage"] == RESPONSES


@pytest.mark.parametrize("native", [None, "real"])
def test_messages_ping_cannot_supply_or_change_a_billing_id(native):
    events = frames("messages")
    if native:
        events[0]["message"]["id"] = native
    events[0]["message"]["usage"] = {"input_tokens": 9}
    events[-2]["usage"] = {"output_tokens": 4}
    events.insert(1, {"type": "ping", "message_id": "unrelated", "usage": {"output_tokens": 999}})
    obj = capture("messages", events)
    assert obj.get("id") == native
    assert obj["usage"] == {"input_tokens": 9, "output_tokens": 4}


def test_messages_start_reference_alone_is_not_the_native_id():
    events = frames("messages")
    events[0]["message_id"] = "reference"
    assert "id" not in capture("messages", events)


def test_messages_retains_start_cache_and_replaces_provisional_output():
    events = frames("messages")
    initial = {
        "input_tokens": 9,
        "output_tokens": 1,
        "total_tokens": 17,
        "cache_read_input_tokens": 4,
        "cache_creation_input_tokens": 3,
        "cache_creation": {"ephemeral_1h_input_tokens": 2, "ephemeral_5m_input_tokens": 1},
        "output_tokens_details": {"thinking_tokens": 1},
    }
    events[0]["message"].update(id="m", usage=initial)
    events[-2].update(
        message_id="m",
        usage={
            "input_tokens": 9,
            "cache_read_input_tokens": 4,
            "cache_creation": {"ephemeral_5m_input_tokens": 1},
            "output_tokens": 4,
            "output_tokens_details": {},
        },
    )
    obj = capture("messages", events)
    assert obj["id"] == "m" and "total_tokens" not in obj["usage"]
    row = meter.normalize("messages", obj, 128)
    assert (row["input_tokens"], row["output_tokens"], row["reasoning_tokens"]) == (16, 4, None)
    assert (row["read_tokens"], row["write_tokens"], row["write_1h_tokens"]) == (4, 3, 2)


@pytest.mark.parametrize("initial", [0, 1])
@pytest.mark.parametrize("details", [{}, {"output_tokens_details": {}}, {"output_tokens_details": None}])
def test_messages_missing_final_thinking_split_cannot_be_priced_from_start(initial, details):
    events = frames("messages")
    events[0]["message"]["usage"] = {
        "input_tokens": 10,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "output_tokens": 1,
        "output_tokens_details": {"thinking_tokens": initial},
    }
    events[-2]["usage"] = dict(output_tokens=40, **details)
    row = meter.normalize("messages", capture("messages", events), 128)
    assert row["usage_status"] == "ok" and row["reasoning_tokens"] is None
    tariff = {"input": "2", "output": "10", "reasoning": "1"}
    assert billing.price(tariff, dict(row, api="messages"))["cost_status"] == "unknown_split"
    events[-2]["usage"]["output_tokens_details"] = {"thinking_tokens": 36}
    row = meter.normalize("messages", capture("messages", events), 128)
    assert billing.price(tariff, dict(row, api="messages"))["expected_usd"] == "0.000096"


@pytest.mark.parametrize("total", [3, 10, 12, 99999])
def test_messages_final_delta_may_omit_total_but_cannot_hide_a_bad_opening_sum(total):
    events = frames("messages")
    events[0]["message"]["usage"] = {
        "input_tokens": 10,
        "output_tokens": 1,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "total_tokens": total,
    }
    events[-2]["usage"] = {"output_tokens": 4}
    invalid("messages", capture("messages", events))


@pytest.mark.parametrize("total", [9, 10, 13, 14])
def test_messages_total_without_opening_output_is_bounded_by_input_and_final_output(total):
    events = frames("messages")
    events[0]["message"]["usage"] = {"input_tokens": 8, "total_tokens": total}
    events[-2]["usage"] = {
        "output_tokens": 3,
        "cache_read_input_tokens": 1,
        "cache_creation_input_tokens": 1,
    }
    obj = capture("messages", events)
    if 10 <= total <= 13:
        assert meter.normalize("messages", obj, 128)["usage_status"] == "ok"
    else:
        invalid("messages", obj)


@pytest.mark.parametrize("missing", ["cache_read_input_tokens", "cache_creation_input_tokens"])
def test_messages_no_cache_counts_inferred_from_early_total(missing):
    events = frames("messages")
    start = {
        "input_tokens": 9,
        "cache_read_input_tokens": 2,
        "cache_creation_input_tokens": 3,
        "output_tokens": 1,
        "total_tokens": 15,
    }
    del start[missing]
    events[0]["message"]["usage"] = start
    events[-2]["usage"] = {"output_tokens": 4}
    obj = capture("messages", events)
    assert missing not in obj["usage"]
    row = meter.normalize("messages", obj, 128)
    assert row["usage_status"] == "ok"
    tariff = {"input": "2", "output": "10", "read": "1", "write": "3"}
    assert billing.price(tariff, dict(row, api="messages"))["cost_status"] == "unknown_split"


@pytest.mark.parametrize("aggregate", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_messages_split_ttls_can_arrive_in_separate_frames(aggregate, reverse):
    events = frames("messages")
    short = {"ephemeral_5m_input_tokens": 3}
    long = {"ephemeral_1h_input_tokens": 2}
    first, last = (long, short) if reverse else (short, long)
    start = {
        "input_tokens": 9,
        "cache_read_input_tokens": 2,
        "cache_creation": first,
        "output_tokens": 1,
        "total_tokens": 17,
    }
    if aggregate:
        start["cache_creation_input_tokens"] = 5
    events[0]["message"]["usage"] = start
    events[-2]["usage"] = {"cache_creation": last, "output_tokens": 4}
    row = meter.normalize("messages", capture("messages", events), 128)
    assert (row["input_tokens"], row["write_tokens"], row["write_1h_tokens"]) == (16, 5, 2)
    tariff = {"input": "2", "output": "10", "read": "1", "write": "3", "write_1h": "5"}
    assert billing.price(tariff, dict(row, api="messages"))["expected_usd"] == "0.000079"


@pytest.mark.parametrize(
    "bucket,hour", [("ephemeral_5m_input_tokens", 0), ("ephemeral_1h_input_tokens", 2)]
)
def test_messages_single_ttl_is_not_lost_when_the_other_bucket_is_omitted(bucket, hour):
    events = frames("messages")
    events[0]["message"]["usage"] = {
        "input_tokens": 9,
        "cache_read_input_tokens": 2,
        "cache_creation": {bucket: 2},
    }
    events[-2]["usage"] = {"output_tokens": 4, "total_tokens": 17}
    row = meter.normalize("messages", capture("messages", events), 128)
    assert (row["input_tokens"], row["write_tokens"], row["write_1h_tokens"]) == (13, 2, hour)


@pytest.mark.parametrize(
    "split",
    [
        {"ephemeral_1h_input_tokens": 5},
        {"ephemeral_1h_input_tokens": 2},
        {"ephemeral_1h_input_tokens": 2, "ephemeral_5m_input_tokens": 0},
        {"ephemeral_5m_input_tokens": None},
        {"ephemeral_24h_input_tokens": 3},
    ],
)
def test_messages_wrong_ttl_counts_are_invalid(split):
    events = frames("messages")
    events[0]["message"]["usage"] = {
        "input_tokens": 9,
        "cache_read_input_tokens": 2,
        "cache_creation_input_tokens": 3,
        "cache_creation": split,
    }
    events[-2]["usage"] = {"output_tokens": 4}
    invalid("messages", capture("messages", events))


@pytest.mark.parametrize(
    "change",
    [
        {"input_tokens": 10},
        {"cache_read_input_tokens": 1},
        {"cache_creation_input_tokens": 2},
        {"cache_creation": {"ephemeral_1h_input_tokens": 2}},
        {"output_tokens": 1},
        {"output_tokens_details": {"thinking_tokens": 1}},
    ],
)
def test_messages_conflicts_are_invalid_even_if_last_snapshot_looks_valid(change):
    events = frames("messages")
    events[0]["message"]["usage"] = {
        "input_tokens": 9,
        "cache_read_input_tokens": 2,
        "cache_creation_input_tokens": 3,
        "cache_creation": {"ephemeral_1h_input_tokens": 3},
        "output_tokens": 2,
        "output_tokens_details": {"thinking_tokens": 2},
    }
    events[-2]["usage"] = {"output_tokens": 4, **change}
    invalid("messages", capture("messages", events))


def gemini_events():
    first = {"candidates": [{"content": {"role": "model", "parts": [{"text": "KYA"}]}}]}
    first.update(responseId="g", usageMetadata=dict(GEMINI, candidatesTokenCount=1, totalTokenCount=12))
    last = frames("gemini")[0]
    last["candidates"][0]["content"]["parts"][0]["text"] = "_OK"
    return [first, dict(last, usageMetadata=GEMINI)]


def test_gemini_terminal_counts_are_cumulative_and_id_may_be_early():
    events = gemini_events()
    obj = capture("gemini", events)
    assert obj == {"responseId": "g", "usageMetadata": GEMINI}
    row = meter.normalize("gemini", obj, 128)
    assert (row["input_tokens"], row["output_tokens"], row["read_tokens"]) == (9, 6, 3)


def test_gemini_partial_total_can_include_an_unreported_interim_thought_count():
    events = gemini_events()
    del events[0]["usageMetadata"]["thoughtsTokenCount"]
    assert capture("gemini", events)["usageMetadata"] == GEMINI


@pytest.mark.parametrize(
    "change",
    [
        {"promptTokenCount": 8},
        {"cachedContentTokenCount": 2},
        {"candidatesTokenCount": 5},
        {"thoughtsTokenCount": 3},
        {"toolUsePromptTokenCount": 1},
        {"totalTokenCount": 11},
        {"totalTokenCount": 13},
        {"totalTokenCount": 16},
    ],
)
def test_gemini_rejects_reversals_and_changed_input(change):
    events = gemini_events()
    events[0]["usageMetadata"].update(change)
    invalid("gemini", capture("gemini", events))


@pytest.mark.parametrize("api", contract.APIS)
def test_interim_counts_cannot_replace_the_final_snapshot(api):
    events = frames(api)
    if api == "chat":
        events[0]["usage"] = CHAT
    elif api == "responses":
        early = {"status": "in_progress", "usage": RESPONSES}
        events.insert(0, {"type": "response.in_progress", "response": early})
    elif api == "messages":
        events[0]["message"]["usage"] = RESPONSES
        events[-2]["usage"] = {"input_tokens": 9}
    else:
        events = gemini_events()
        del events[-1]["usageMetadata"]
    obj = capture(api, events)
    assert "usage" not in obj and "usageMetadata" not in obj
    assert meter.normalize(api, obj, 128)["usage_status"] == "missing"


@pytest.mark.parametrize("api", contract.APIS)
def test_conflicting_response_ids_are_unusable_even_if_later_repeated(api):
    # Strict decoding normally rejects these. Extraction alone must never pick a winner.
    events = frames(api)
    if api == "chat":
        for event, value in zip(events, ("a", "b", "a")):
            event["id"] = value
    elif api == "responses":
        events[0]["response_id"] = "a"
        events[-1]["response"]["id"] = "b"
    elif api == "messages":
        events[0]["message"]["id"] = "a"
        events[-2]["message_id"] = "b"
    else:
        events = gemini_events()
        events[-1]["responseId"] = "b"
    obj = extract(api, demo._sse(api, events)["sse"])
    assert "id" not in obj and "responseId" not in obj
