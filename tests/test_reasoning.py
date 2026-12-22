import json

import pytest

from kya import Reply, Request, Scenario, Target, reasoning, run_suite
from kya.contract import APIS, Inconclusive, Violation
from kya.demo import _text

PROBES = (reasoning.enabled, reasoning.disabled)
COUNTERS = ("chat", "responses", "gemini")


def _exchange(api, probe=reasoning.enabled, edit=lambda r: None):
    seen = []

    def send(body):
        seen.append(body)
        name = "reasoning.json" if probe is reasoning.enabled else "reasoning_off.json"
        request = Request(Target("local", api, "any-model"), name, 1, False, body)
        reply = reasoning.demo_reply(request)
        edit(reply)
        return reply

    assert probe(api, "any-model", send) is None
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", PROBES)
def test_native_settings_and_one_bounded_call(api, probe):
    body = _exchange(api, probe)
    on = probe is reasoning.enabled
    cap = 2048 if on else 128
    assert not body.keys() & {"stream", "tools", "tool_choice", "toolConfig", "include"}
    if api == "gemini":
        assert "model" not in body
        assert body["generationConfig"] == {
            "maxOutputTokens": cap,
            "thinkingConfig": {"thinkingBudget": 1024 if on else 0, "includeThoughts": on},
        }
        task = body["contents"][0]["parts"][0]["text"]
    else:
        assert body["model"] == "any-model"
        task = body["input" if api == "responses" else "messages"][0]["content"]
        if api == "messages":
            expected = {"type": "enabled", "budget_tokens": 1024} if on else {"type": "disabled"}
            assert body["thinking"] == expected and body["max_tokens"] == cap
        elif api == "chat":
            assert body["reasoning_effort"] == ("medium" if on else "none")
            assert body["max_completion_tokens"] == cap
        else:
            expected = {"effort": "medium", "summary": "auto"} if on else {"effort": "none"}
            assert body["reasoning"] == expected
            assert body["max_output_tokens"] == cap and body["store"] is False
    assert task.endswith("Reply with only the integer.") and "64" not in task


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", PROBES)
def test_correct_text_alone_is_not_positive_evidence(api, probe):
    if api == "messages" and probe is reasoning.disabled:
        # The observable off contract in Messages is an answer without thinking blocks.
        probe(api, "model", lambda _: _text(api, "64", False))
    else:
        with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
            probe(api, "model", lambda _: _text(api, "64", False))


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", PROBES)
def test_always_check_visible_answer_even_if_evidence_is_missing(api, probe):
    with pytest.raises(Violation, match="incorrect_value"):
        probe(api, "model", lambda _: _text(api, "65", False))


@pytest.mark.parametrize(
    "api,edit,reason",
    [
        ("chat", lambda r: r["choices"][0]["message"].update(content="65"), "incorrect_value"),
        ("chat", lambda r: r["choices"][0].update(finish_reason="length"), "bad_finish"),
        ("messages", lambda r: r["content"][-1].update(text="65"), "incorrect_value"),
        ("messages", lambda r: r["content"].pop(), "wrong_item_count"),
        ("responses", lambda r: r["output"][-1]["content"][0].update(text="65"), "incorrect_value"),
        ("responses", lambda r: r["output"][0].update(status="incomplete"), "bad_finish"),
        (
            "gemini",
            lambda r: r["candidates"][0]["content"]["parts"][-1].update(text="65"),
            "incorrect_value",
        ),
        ("gemini", lambda r: r["candidates"][0]["content"]["parts"].pop(), "empty_response"),
    ],
)
def test_positive_signals_never_replace_a_completed_correct_answer(api, edit, reason):
    with pytest.raises(Violation, match=reason):
        _exchange(api, edit=edit)


def test_redacted_or_signed_claude_block_without_public_thought_text():
    def redact(reply):
        reply["content"][0] = {"type": "redacted_thinking", "data": "opaque"}

    _exchange("messages", edit=redact)
    _exchange("messages", edit=lambda r: r["content"][0].update(thinking="synthetic"))


@pytest.mark.parametrize(
    "block",
    [
        {"type": "thinking", "thinking": "synthetic"},
        {"type": "thinking", "thinking": False, "signature": "opaque"},
        {"type": "thinking", "thinking": "synthetic", "signature": " "},
        {"type": "redacted_thinking", "data": ""},
        {"type": "redacted_thinking", "data": 1},
    ],
)
def test_malformed_claude_blocks_cannot_prove_reasoning(block):
    with pytest.raises(Violation, match="invalid_reasoning"):
        _exchange("messages", edit=lambda r: r["content"].__setitem__(0, block))


@pytest.mark.parametrize("api", APIS)
def test_off_rejects_positive_evidence(api):
    body = _exchange(api)
    req = Request(Target("local", api, "any-model"), "reasoning.json", 1, False, body)
    with pytest.raises(Violation, match="unexpected_reasoning"):
        reasoning.disabled(api, "any-model", lambda _: reasoning.demo_reply(req))


@pytest.mark.parametrize("api", COUNTERS)
def test_zero_is_not_proof_of_enabling(api):
    body = _exchange(api, reasoning.disabled)
    req = Request(Target("local", api, "any-model"), "reasoning_off.json", 1, False, body)
    with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
        reasoning.enabled(api, "any-model", lambda _: reasoning.demo_reply(req))


@pytest.mark.parametrize("api", ("responses", "gemini"))
def test_summary_or_thought_and_valid_counter_are_independent_signals(api):
    key = "usage" if api == "responses" else "usageMetadata"
    _exchange(api, edit=lambda r: r.pop(key))
    if api == "responses":
        _exchange(api, edit=lambda r: r["output"].pop(0))
        _exchange(api, edit=lambda r: r["output"][0].update(summary=[]))
    else:
        _exchange(api, edit=lambda r: r["candidates"][0]["content"]["parts"].pop(0))


@pytest.mark.parametrize(
    "api,edit",
    [
        ("responses", lambda r: r["usage"]["output_tokens_details"].update(reasoning_tokens=0)),
        ("gemini", lambda r: r["usageMetadata"].update(thoughtsTokenCount=0, totalTokenCount=42)),
    ],
)
def test_positive_summary_and_explicit_zero_cannot_both_be_true(api, edit):
    with pytest.raises(Violation, match="conflicting_reasoning"):
        _exchange(api, edit=edit)


@pytest.mark.parametrize("bad", [True, -1, 3.0, "3", None, [], {}])
@pytest.mark.parametrize("api", COUNTERS)
def test_invalid_counter_is_not_masked_by_another_signal(api, bad):
    def edit(reply):
        if api == "gemini":
            reply["usageMetadata"]["thoughtsTokenCount"] = bad
        else:
            key = "completion_tokens_details" if api == "chat" else "output_tokens_details"
            reply["usage"][key]["reasoning_tokens"] = bad

    with pytest.raises(Violation, match="invalid_token_count"):
        _exchange(api, edit=edit)


@pytest.mark.parametrize(
    "api,edit,code",
    [
        (
            "chat",
            lambda r: r["usage"]["completion_tokens_details"].update(reasoning_tokens=27),
            "usage_subset",
        ),
        (
            "responses",
            lambda r: r["usage"]["output_tokens_details"].update(reasoning_tokens=26),
            "empty_output_usage",
        ),
        ("responses", lambda r: r["usage"].update(output_tokens_details=[]), "invalid_usage"),
        ("gemini", lambda r: r["usageMetadata"].update(totalTokenCount=42), "usage_total"),
        (
            "gemini",
            lambda r: r["usageMetadata"].update(candidatesTokenCount=0, totalTokenCount=64),
            "empty_output_usage",
        ),
    ],
)
def test_invalid_usage_never_confirms_the_mode(api, edit, code):
    with pytest.raises(Violation, match=code):
        _exchange(api, edit=edit)


@pytest.mark.parametrize(
    "api,edit",
    [
        ("chat", lambda r: r["usage"].pop("completion_tokens_details")),
        ("chat", lambda r: r["choices"][0]["message"].update(reasoning_content="synthetic")),
        ("responses", lambda r: r["usage"]["output_tokens_details"].pop("reasoning_tokens")),
        ("responses", lambda r: r["output"].insert(0, {"type": "reasoning", "summary": []})),
        ("gemini", lambda r: r["usageMetadata"].pop("thoughtsTokenCount")),
    ],
)
def test_missing_or_ambiguous_evidence_is_not_off(api, edit):
    with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
        _exchange(api, reasoning.disabled, edit)


def test_empty_summary_and_signature_on_plain_text_do_not_confirm_reasoning():
    def empty(reply):
        reply.pop("usage")
        reply["output"][0].update(summary=[], encrypted_content="opaque")

    def signature(reply):
        reply.pop("usageMetadata")
        parts = reply["candidates"][0]["content"]["parts"]
        parts.pop(0)
        parts[0]["thoughtSignature"] = "opaque"

    for api, edit in (("responses", empty), ("gemini", signature)):
        with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
            _exchange(api, edit=edit)


def test_responses_echo_can_contradict_but_never_confirm_the_mode():
    def echo_none(reply):
        reply["reasoning"] = {"effort": "none"}

    def echo_medium(reply):
        reply["reasoning"] = {"effort": "medium"}

    with pytest.raises(Violation, match="conflicting_reasoning"):
        _exchange("responses", reasoning.enabled, echo_none)
    with pytest.raises(Violation, match="conflicting_reasoning"):
        _exchange("responses", reasoning.disabled, echo_medium)
    reply = _text("responses", "64", False)
    echo_medium(reply)
    with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
        reasoning.enabled("responses", "model", lambda _: reply)


@pytest.mark.parametrize("api", ("responses", "gemini"))
def test_summary_does_not_override_zero_output_in_partial_usage(api):
    def edit(reply):
        if api == "responses":
            reply["usage"] = {"output_tokens": 0}
        else:
            reply["usageMetadata"] = {"candidatesTokenCount": 0}

    with pytest.raises(Violation, match="empty_output_usage"):
        _exchange(api, edit=edit)


@pytest.mark.parametrize("api", COUNTERS)
def test_partial_counter_cannot_confirm_zero_without_usage_context(api):
    def edit(reply):
        if api == "gemini":
            reply["usageMetadata"].pop("totalTokenCount")
        else:
            reply["usage"].pop("total_tokens")

    with pytest.raises(Inconclusive, match="missing_usage"):
        _exchange(api, reasoning.disabled, edit)


@pytest.mark.parametrize(
    "summary",
    [None, "text", [1], [{"type": "text", "text": "x"}], [{"type": "summary_text", "text": " "}]],
)
def test_malformed_responses_summary(summary):
    with pytest.raises(Violation, match="invalid_reasoning"):
        _exchange("responses", edit=lambda r: r["output"][0].update(summary=summary))


@pytest.mark.parametrize("api", APIS)
def test_reports_never_include_reasoning_or_provider_errors(api):
    def transport(request):
        if request.scenario == "reasoning_off.json":
            return Reply(400, "application/json", '{"error":{"message":"private-unsupported"}}')
        reply = reasoning.demo_reply(request)
        return Reply(200, "application/json", json.dumps(reply).replace("synthetic", "private-marker"))

    cases = (
        Scenario("reasoning.json", 1, reasoning.enabled),
        Scenario("reasoning_off.json", 1, reasoning.disabled),
    )
    report = run_suite([Target("local", api, "model")], {"local": transport}, scenarios=cases, max_calls=2)
    assert [row["status"] for row in report["rows"]] == ["PASS", "FAIL"]
    assert report["rows"][1]["reason"] == "http_status"
    assert "private" not in json.dumps(report)


STREAMS = (reasoning.enabled_stream, reasoning.disabled_stream)


def _stream_exchange(api, probe=reasoning.enabled_stream, edit=None):
    seen = []

    def send(body):
        seen.append(body)
        name = "reasoning.sse" if probe is reasoning.enabled_stream else "reasoning_off.sse"
        request = Request(Target("local", api, "any-model"), name, 1, True, body)
        reply = reasoning.demo_reply(request)
        if edit:
            reply["sse"] = edit(reply["sse"])
        return reply

    assert probe(api, "any-model", send) is None
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", STREAMS)
def test_stream_matches_json_and_requests_chat_usage(api, probe):
    expected = _exchange(api, PROBES[STREAMS.index(probe)])
    if api == "chat":
        expected["stream_options"] = {"include_usage": True}
    assert _stream_exchange(api, probe) == expected


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", STREAMS)
def test_incomplete_stream_never_confirms_reasoning(api, probe):
    def drop_terminal(raw):
        return raw.rstrip().rsplit("\n\n", 1)[0] + "\n\n"

    with pytest.raises(Violation, match="invalid_stream"):
        _stream_exchange(api, probe, edit=drop_terminal)


@pytest.mark.parametrize("probe", STREAMS)
def test_missing_chat_trailer_is_inconclusive(probe):
    def drop_trailer(raw):
        return "\n\n".join(event for event in raw.split("\n\n") if '"usage"' not in event)

    with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
        _stream_exchange("chat", probe, edit=drop_trailer)


def test_responses_stream_must_match_summary_in_snapshot():
    with pytest.raises(Violation, match="invalid_stream"):
        _stream_exchange("responses", edit=lambda raw: raw.replace('"delta": "s"', '"delta": "x"', 1))


def _edit_frame(raw, index, change):
    events = raw.split("\n\n")
    obj = json.loads(events[index].removeprefix("data: "))
    change(obj)
    events[index] = "data: " + json.dumps(obj)
    return "\n\n".join(events)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "api,block,reason",
    [
        ("messages", {"input_tokens": 40, "output_tokens": 0}, "empty_output_usage"),
        ("responses", {"input_tokens": 40, "output_tokens": 26, "total_tokens": 1}, "usage_total"),
        (
            "gemini",
            {"promptTokenCount": 40, "candidatesTokenCount": 2, "totalTokenCount": 1},
            "usage_total",
        ),
    ],
)
def test_marker_cannot_override_contradictory_usage(api, block, reason, stream):
    def edit(obj):
        reply = obj["response"] if stream and api == "responses" else obj
        reply["usageMetadata" if api == "gemini" else "usage"] = block

    with pytest.raises(Violation, match=reason):
        if stream:
            _stream_exchange(api, edit=lambda raw: _edit_frame(raw, -3 if api == "messages" else -2, edit))
        else:
            _exchange(api, edit=edit)


def test_messages_initial_and_final_usage_have_different_roles():
    def edit(raw):
        initial = {"input_tokens": 12, "output_tokens": 1}
        raw = _edit_frame(raw, 0, lambda frame: frame["message"].update(usage=initial))
        return _edit_frame(raw, -3, lambda frame: frame.update(usage={"output_tokens": 7}))

    _stream_exchange("messages", edit=edit)


@pytest.mark.parametrize("api", ["chat", "gemini"])
def test_positive_partial_counter_cannot_end_as_zero(api):
    def edit(obj):
        if api == "chat":
            obj["usage"] = {"completion_tokens_details": {"reasoning_tokens": 5}}
        else:
            obj["usageMetadata"] = {"thoughtsTokenCount": 5}

    with pytest.raises(Violation, match="invalid_stream"):
        _stream_exchange(api, reasoning.disabled_stream, edit=lambda raw: _edit_frame(raw, 0, edit))


def test_nonstandard_chat_marker_cannot_confirm_disabled_stream():
    def edit(obj):
        obj["choices"][0]["delta"]["reasoning_content"] = "private-marker"

    def changed(raw):
        return _edit_frame(raw, 0, edit)

    with pytest.raises(Inconclusive, match="missing_reasoning_evidence"):
        _stream_exchange("chat", reasoning.disabled_stream, edit=changed)
    _stream_exchange("chat", reasoning.enabled_stream, edit=changed)


@pytest.mark.parametrize("effort", ["none ", "disabled", "high"])
def test_wrong_echoed_effort_cannot_confirm_requested_setting(effort):
    with pytest.raises(Violation, match="conflicting_reasoning"):
        _exchange("responses", edit=lambda reply: reply.update(reasoning={"effort": effort}))


def test_gemini_stream_validates_final_counts_against_earlier_thought():
    with pytest.raises(Violation, match="conflicting_reasoning"):
        _stream_exchange(
            "gemini", edit=lambda raw: raw.replace('"thoughtsTokenCount": 24', '"thoughtsTokenCount": 0')
        )


def test_messages_stream_must_close_thinking_with_a_signature():
    with pytest.raises(Violation, match="invalid_stream"):
        _stream_exchange(
            "messages", edit=lambda raw: raw.replace('"signature": "synthetic"', '"signature": ""')
        )


@pytest.mark.parametrize("api", APIS)
def test_reports_never_contain_streamed_markers(api):
    def transport(request):
        assert request.stream and request.body.get("stream") is (None if api == "gemini" else True)
        stream = reasoning.demo_reply(request)
        return Reply(200, stream["content_type"], stream["sse"])

    cases = (
        Scenario("reasoning.sse", 1, reasoning.enabled_stream, stream=True),
        Scenario("reasoning_off.sse", 1, reasoning.disabled_stream, stream=True),
    )
    report = run_suite([Target("local", api, "model")], {"local": transport}, scenarios=cases, max_calls=2)
    assert [row["status"] for row in report["rows"]] == ["PASS", "PASS"]
    assert "synthetic" not in json.dumps(report)
