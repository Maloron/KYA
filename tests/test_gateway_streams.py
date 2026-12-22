"""Protocol regressions reproduced with synthetic streams and usage only."""

import json
from dataclasses import replace

import pytest

from kya import Reply, Target, contract, demo, plan, profile, run_suite
from kya.stream import _events

CASES = {s.name: s for s in profile("extended")}


def check(api, name, adapter, framing="strict"):
    target = Target("probe", api, "model", stream_profile=framing)
    case = CASES[name]
    return run_suite([target], {"probe": adapter}, max_calls=case.calls, scenarios=[case])["rows"][0]


def gateway(request, change=None):
    reply = demo.transport(request)
    frames = list(_events(reply.body))
    if request.target.api == "responses":
        frames.append(None)
    else:
        for chunk in frames[:-1]:
            chunk["id"] = "mock"
        frames.insert(
            -1,
            {
                "id": "mock",
                "usage": {"total_tokens": 10, "prompt_tokens": 4, "completion_tokens": 6},
                "choices": [{"index": 0, "delta": {}}],
            },
        )
    if change:
        change(frames)
    return replace(
        reply, body="".join("data: " + ("[DONE]" if f is None else json.dumps(f)) + "\n\n" for f in frames)
    )


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("name", ["text.sse", "parallel.sse"])
def test_profile_is_opt_in_and_counts_each_turn(api, name):
    strict = check(api, name, gateway)
    assert strict["reason"] == "invalid_stream" and strict["stream_profile_hint"] == "litellm"
    row = check(api, name, gateway, "litellm")
    assert row["status"] == "PASS"
    kind = "chat_usage_placeholder" if api == "chat" else "responses_done_suffix"
    assert row["stream_adjustments"] == [{"turn": i + 1, "kind": kind} for i in range(CASES[name].calls)]
    strict_peer = check(api, name, demo.transport, "litellm")
    assert strict_peer["status"] == "PASS" and "stream_adjustments" not in strict_peer


@pytest.mark.parametrize("name", ["text.sse", "parallel.sse"])
@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f[-2].update(id="changed"),
        lambda f: f[-2].pop("usage"),
        lambda f: f[-2].update(usage={}),
        lambda f: f[-2]["usage"].update(total_tokens=-1),
        lambda f: f[-2]["usage"].update(completion_tokens=0, total_tokens=4),
        lambda f: f[-2]["usage"].update(prompt_tokens=0, total_tokens=6),
        lambda f: f[-2]["usage"].update(prompt_tokens_details={"cached_tokens": 5}),
        lambda f: f[-2]["usage"].update(completion_tokens_details={"reasoning_tokens": 7}),
        lambda f: f[-2].update(choices=[], type="response.failed"),
        lambda f: f[-2].update(choices=[], function_call={"name": "late"}),
        lambda f: f[-2].update(choices=[], refusal="private"),
        lambda f: f[-2].update(choices=[], reasoning_content="private"),
        lambda f: f[-2].update(choices=[], delta={"content": "private"}),
        lambda f: f[-2]["usage"].update(completion_tokens=True),
        lambda f: f[-2].update(type="response.failed"),
        lambda f: f[-2].update(delta={"content": "private"}),
        lambda f: f[-2].update(tool_calls=[{}]),
        lambda f: f[-2]["choices"][0].update(index=False),
        lambda f: f[-2]["choices"][0].update(finish_reason="stop"),
        lambda f: f[-2]["choices"][0]["delta"].update(content="private"),
        lambda f: f[-2]["choices"][0]["delta"].update(tool_calls=[]),
        lambda f: f[-2]["choices"].append({"index": 0, "delta": {}}),
        lambda f: f.insert(-1, f[-2]),
        lambda f: f[-3].update(usage={"total_tokens": 99}),
        lambda f: f.pop(-3),
        lambda f: f.pop(),
    ],
)
def test_placeholder_never_hides_invalid_chat_output(name, edit):
    row = check("chat", name, lambda q: gateway(q, edit), "litellm")
    assert (row["status"], row["reason"]) == ("FAIL", "invalid_stream")
    assert "private" not in str(row)


@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f.pop(-2),
        lambda f: f.append(None),
        lambda f: f.insert(0, None),
        lambda f: f.append({"type": "error", "message": "private"}),
        lambda f: f[-2].update(type="response.incomplete"),
        lambda f: f[-2]["response"].update(status="failed"),
    ],
)
def test_done_cannot_complete_or_repair_a_broken_response(edit):
    strict = check("responses", "text.sse", lambda q: gateway(q, edit))
    assert "stream_profile_hint" not in strict
    row = check("responses", "text.sse", lambda q: gateway(q, edit), "litellm")
    assert row["status"] == "FAIL" and "private" not in str(row)


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("turn", [1, 2])
def test_hint_checks_only_the_failed_turn_without_retry(api, turn):
    calls = []

    def peer(req):
        calls.append(req.turn)
        return gateway(req) if req.turn == turn else demo.transport(req)

    row = check(api, "tool.sse", peer)
    assert row["stream_profile_hint"] == "litellm" and row["status"] == "FAIL"
    assert row["calls"] == turn and calls == list(range(1, turn + 1))


@pytest.mark.parametrize("name", ["text.sse", "parallel.sse", "tool.sse", "no_tool.sse"])
def test_native_inline_usage_does_not_need_normalization(name):
    def inline(frames):
        trailer = frames.pop(-2)
        frames[-2]["usage"] = trailer["usage"]

    for mode in ("strict", "litellm"):
        row = check("chat", name, lambda q: gateway(q, inline), mode)
        assert row["status"] == "PASS" and "stream_adjustments" not in row


def azure(frames):
    base = {"object": "chat.completion.chunk", "created": 123, "model": "model"}
    frames[0].update(base)
    frames.insert(0, {**base, "id": "", "choices": []})


@pytest.mark.parametrize("name", ["text.sse", "parallel.sse"])
@pytest.mark.parametrize("usage", ["inline", "separate", "absent"])
def test_azure_prelude(name, usage):
    def edit(frames):
        azure(frames)
        if usage != "separate":
            trailer = frames.pop(-2)
            if usage == "inline":
                frames[-2]["usage"] = trailer["usage"]

    def adapter(req):
        return gateway(req, edit)

    assert check("chat", name, adapter)["reason"] == "invalid_stream"
    row = check("chat", name, adapter, "litellm")
    assert row["status"] == "PASS"
    kinds = ["chat_empty_prelude"]
    if usage == "separate":
        kinds.append("chat_usage_placeholder")
    assert row["stream_adjustments"] == [
        {"turn": i + 1, "kind": k} for i in range(CASES[name].calls) for k in kinds
    ]


@pytest.mark.parametrize("name", ["text.sse", "parallel.sse"])
@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f[0].update(id="changed"),
        lambda f: f[0].update(error={"message": "private"}),
        lambda f: f[0].update(usage={}),
        lambda f: f[0].update(type="response.failed"),
        lambda f: f[0].update(delta={"content": "private"}),
        lambda f: f[0].update(choices=f[1]["choices"]),
        lambda f: f[0].update(model="other"),
        lambda f: f[2].update(model="other"),
        lambda f: f[-2].update(model="other"),
        lambda f: f[0].update(created=124),
        lambda f: f[1].update(id=""),
        lambda f: f[1].update(created=True),
        lambda f: f[1].update(object="other"),
        lambda f: f.insert(1, f[0]),
        lambda f: f.insert(2, f.pop(0)),
        lambda f: f.pop(),
        lambda f: f.__delitem__(slice(1, -1)),
        lambda f: f[-2]["choices"][0]["delta"].update(content="private"),
    ],
)
def test_reject_broken_azure_streams(name, edit):
    def modify(frames):
        azure(frames)
        edit(frames)

    row = check("chat", name, lambda q: gateway(q, modify), "litellm")
    assert (row["status"], row["reason"]) == ("FAIL", "invalid_stream")
    assert "private" not in str(row)


def test_different_stream_profiles_are_not_comparable():
    strict = Target("ref", "chat", "model")
    other = Target("other", "chat", "model", "litellm")
    with pytest.raises(ValueError):
        Target("bad", "messages", "model", "litellm")
    assert plan([strict, other])["stream_profiles"] == {"other": "litellm"}
    rows = run_suite(
        [strict, other],
        {"ref": demo.transport, "other": gateway},
        max_calls=2,
        scenarios=[CASES["text.sse"]],
        reference="ref",
    )["rows"]
    assert rows[-1]["comparison"] == "NOT_COMPARABLE"


@pytest.mark.parametrize("api", contract.APIS)
def test_no_tool_asks_for_text_without_conflicting_instructions(api):
    def peer(req):
        body = req.body
        if api == "gemini":
            assert body["contents"][0]["parts"][0]["text"] == "Reply with exactly KYA_OK."
        else:
            assert (
                body["input" if api == "responses" else "messages"][0]["content"]
                == "Reply with exactly KYA_OK."
            )
        for field in ("tools", "toolConfig" if api == "gemini" else "tool_choice"):
            with pytest.raises(contract.Violation, match="missing_tool_choice"):
                demo.transport(replace(req, body={k: v for k, v in body.items() if k != field}))
        if api != "gemini":
            wrong = "none" if api == "messages" else {"type": "none"}
            with pytest.raises(contract.Violation, match="missing_tool_choice"):
                demo.transport(replace(req, body=dict(body, tool_choice=wrong)))
        return demo.transport(req)

    assert check(api, "no_tool.json", peer)["status"] == "PASS"


def messages(body):
    return lambda _: Reply(200, "application/json", json.dumps(body))


def test_forbidden_tool_empty_answer_and_refusal_are_distinct():
    for blocks, stop, reason in [
        ([], "end_turn", "empty_response"),
        ([], "refusal", "refusal"),
        ([{"type": "tool_use"}], "tool_use", "unexpected_tool_call"),
    ]:
        body = {"role": "assistant", "content": blocks, "stop_reason": stop}
        assert check("messages", "no_tool.json", messages(body))["reason"] == reason


@pytest.mark.parametrize(
    "count,on,answer,reason",
    [
        (43, True, "64", None),
        (0, True, "64", "missing_reasoning_evidence"),
        (False, True, "64", "invalid_token_count"),
        (1.5, True, "64", "invalid_token_count"),
        (47, True, "64", "usage_subset"),
        (46, True, "64", "empty_output_usage"),
        (1, False, "65", "unexpected_reasoning"),
        (0, False, "65", "incorrect_value"),
        (0, False, "64", None),
    ],
)
def test_messages_thinking_counter(count, on, answer, reason):
    body = demo._text("messages", answer, False)
    body["usage"] = {
        "input_tokens": 11,
        "output_tokens": 46,
        "output_tokens_details": {"thinking_tokens": count},
    }
    row = check("messages", "reasoning.json" if on else "reasoning_off.json", messages(body))
    assert row["reason"] == reason
    assert (row["status"] == "PASS") == (reason is None)


def test_zero_counter_conflicts_with_signed_thinking():
    body = demo._text("messages", "64", False)
    body["content"].insert(0, {"type": "thinking", "signature": "hidden", "thinking": ""})
    body["usage"] = {
        "input_tokens": 11,
        "output_tokens": 46,
        "output_tokens_details": {"thinking_tokens": 0},
    }
    row = check("messages", "reasoning.json", messages(body))
    assert row["reason"] == "conflicting_reasoning" and "hidden" not in str(row)


@pytest.mark.parametrize(
    "first,last,reason",
    [
        (8, {}, "unexpected_reasoning"),
        (8, {"thinking_tokens": 0}, "invalid_stream"),
        (True, {"thinking_tokens": 0}, "invalid_stream"),
        (0, {"thinking_tokens": 0}, None),
    ],
)
def test_messages_sse_merges_usage_without_erasing_evidence(first, last, reason):
    def peer(req):
        events = list(_events(demo.transport(req).body))
        events[0]["message"]["usage"] = {
            "input_tokens": 11,
            "output_tokens": 1,
            "output_tokens_details": {"thinking_tokens": first},
        }
        events[-2]["usage"] = {"output_tokens": 46, "output_tokens_details": last}
        return Reply(200, "text/event-stream", "".join("data: " + json.dumps(f) + "\n\n" for f in events))

    row = check("messages", "reasoning_off.sse", peer)
    assert row["reason"] == reason


def test_missing_usage_cannot_hide_a_wrong_answer():
    body = demo._text("messages", "65", False)
    body["usage"] = {"output_tokens": 46}
    row = check("messages", "reasoning.json", messages(body))
    assert row["reason"] == "incorrect_value"
