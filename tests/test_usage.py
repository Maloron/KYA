import pytest

from kya import Request, Target
from kya.contract import APIS, Inconclusive, Violation
from kya.usage import demo_reply, limit, usage


def check(api, probe, edit=lambda reply: None):
    seen = []

    def send(body):
        seen.append(body)
        name = "limit.json" if probe is limit else "usage.json"
        request = Request(Target("offline", api, "model-a"), name, 1, False, body)
        reply = demo_reply(request)
        edit(reply)
        return reply

    assert probe(api, "model-a", send) is None
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", [usage, limit])
def test_native_request_and_one_exchange(api, probe):
    body = check(api, probe)
    assert not body.keys() & {"stream", "tools", "tool_choice", "toolConfig"}
    cap = 16 if probe is limit else 128
    if api == "gemini":
        assert "model" not in body and body["generationConfig"]["maxOutputTokens"] == cap
    else:
        assert body["model"] == "model-a"
        if api == "chat":
            assert body["max_completion_tokens"] == cap and "max_tokens" not in body
        elif api == "responses":
            assert body["max_output_tokens"] == cap and body["store"] is False
        else:
            assert body["max_tokens"] == cap


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("probe", [usage, limit])
def test_no_guessing_from_text_or_finish_when_counters_absent(api, probe):
    key = "usageMetadata" if api == "gemini" else "usage"
    with pytest.raises(Inconclusive, match="missing_usage"):
        check(api, probe, lambda reply: reply.pop(key))


@pytest.mark.parametrize("bad", [True, -3, 3.0, "3", None, [], {}])
def test_no_counter_coercion(bad):
    with pytest.raises(Violation, match="invalid_token_count"):
        check("chat", usage, lambda r: r["usage"].update(completion_tokens=bad))


def test_claude_cache_is_separate_and_can_exceed_uncached_input():
    def cached(reply):
        reply["usage"].update(input_tokens=0, cache_read_input_tokens=45, cache_creation_input_tokens=12)

    check("messages", usage, cached)
    with pytest.raises(Inconclusive, match="missing_usage"):
        check("messages", usage, lambda r: r["usage"].update(input_tokens=0))
    with pytest.raises(Violation, match="empty_input_usage"):
        check(
            "messages",
            usage,
            lambda r: r["usage"].update(
                input_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0
            ),
        )
    with pytest.raises(Violation, match="invalid_token_count"):
        check("messages", usage, lambda r: r["usage"].update(cache_read_input_tokens=False))


def test_gemini_block_and_nullable_responses_reasoning_during_truncation():
    with pytest.raises(Violation, match="bad_finish"):
        check("gemini", limit, lambda r: r.update(promptFeedback={"blockReason": "SAFETY"}))
    check("responses", limit, lambda r: r["output"].insert(0, {"type": "reasoning", "status": None}))


@pytest.mark.parametrize(
    "api,inp,out",
    [
        ("chat", "prompt_tokens_details", "completion_tokens_details"),
        ("responses", "input_tokens_details", "output_tokens_details"),
    ],
)
def test_openai_cache_and_reasoning_are_subsets(api, inp, out):
    def edit(cache, reasoning):
        return lambda r: r["usage"].update(
            {inp: {"cached_tokens": cache}, out: {"reasoning_tokens": reasoning}}
        )

    check(api, usage, edit(12, 1))
    with pytest.raises(Violation, match="usage_subset"):
        check(api, usage, edit(13, 1))
    with pytest.raises(Violation, match="usage_subset"):
        check(api, usage, edit(2, 4))
    with pytest.raises(Violation, match="empty_output_usage"):
        check(api, usage, edit(2, 3))
    with pytest.raises(Violation, match="invalid_usage"):
        check(api, usage, lambda r: r["usage"].update({inp: "invalid"}))
    with pytest.raises(Violation, match="usage_total"):
        check(api, usage, lambda r: r["usage"].update(total_tokens=16))
    with pytest.raises(Inconclusive, match="missing_usage"):
        check(api, usage, lambda r: r["usage"].pop("total_tokens"))


def test_gemini_cached_content_is_in_prompt_and_thoughts_are_separate():
    def edit(**kwargs):
        return lambda r: r["usageMetadata"].update(**kwargs)

    check("gemini", usage, edit(cachedContentTokenCount=10, thoughtsTokenCount=8, totalTokenCount=23))
    with pytest.raises(Violation, match="usage_subset"):
        check("gemini", usage, edit(cachedContentTokenCount=13))
    with pytest.raises(Violation, match="usage_total"):
        check("gemini", usage, edit(thoughtsTokenCount=1))
    with pytest.raises(Violation, match="empty_output_usage"):
        check("gemini", usage, edit(candidatesTokenCount=0, thoughtsTokenCount=3))
    with pytest.raises(Violation, match="output_limit_exceeded"):
        check("gemini", limit, edit(thoughtsTokenCount=2, totalTokenCount=30))


@pytest.mark.parametrize(
    "api,edit",
    [
        ("chat", lambda r: r["choices"][0].update(finish_reason="stop")),
        ("messages", lambda r: r.pop("stop_reason")),
        ("responses", lambda r: r.update(status="completed")),
        ("responses", lambda r: r["incomplete_details"].update(reason="content_filter")),
        ("gemini", lambda r: r["candidates"][0].update(finishReason="STOP")),
    ],
)
def test_token_count_alone_does_not_establish_a_limit(api, edit):
    with pytest.raises(Inconclusive, match="limit_not_observed"):
        check(api, limit, edit)


@pytest.mark.parametrize(
    "api,edit",
    [
        ("chat", lambda r: r["usage"].update(completion_tokens=17, total_tokens=29)),
        ("responses", lambda r: r["usage"].update(output_tokens=17, total_tokens=29)),
        ("messages", lambda r: r["usage"].update(output_tokens=17)),
        ("gemini", lambda r: r["usageMetadata"].update(candidatesTokenCount=17, totalTokenCount=29)),
    ],
)
def test_truncation_marker_cannot_hide_overshoot(api, edit):
    with pytest.raises(Violation, match="output_limit_exceeded"):
        check(api, limit, edit)


@pytest.mark.parametrize("probe", [usage, limit])
def test_no_false_success_for_usage_without_output_or_error_envelope(probe):
    with pytest.raises(Violation, match="empty_output_usage"):
        check("messages", probe, lambda r: r["usage"].update(output_tokens=0))
    with pytest.raises(Violation, match="upstream_error"):
        check("responses", probe, lambda r: r.update(error={"message": "private"}))


@pytest.mark.parametrize(
    "api,edit",
    [
        ("chat", lambda r: r["usage"].update(completion_tokens=129, total_tokens=141)),
        ("responses", lambda r: r["usage"].update(output_tokens=129, total_tokens=141)),
        ("messages", lambda r: r["usage"].update(output_tokens=129)),
        ("gemini", lambda r: r["usageMetadata"].update(thoughtsTokenCount=126, totalTokenCount=141)),
    ],
)
def test_usage_does_not_ignore_its_own_output_limit(api, edit):
    with pytest.raises(Violation, match="output_limit_exceeded"):
        check(api, usage, edit)


@pytest.mark.parametrize(
    "api,edit",
    [
        ("messages", lambda r: r.update(content=[42])),
        ("messages", lambda r: r["content"].append({"type": "tool_use"})),
        ("messages", lambda r: r["content"][0].update(text=False)),
        ("gemini", lambda r: r["candidates"][0]["content"].update(parts=[False])),
        ("gemini", lambda r: r["candidates"][0]["content"]["parts"][0].update(functionCall={})),
        ("gemini", lambda r: r["candidates"][0]["content"]["parts"][0].update(thought="false")),
        ("chat", lambda r: r["choices"][0]["message"].update(refusal="private")),
        ("chat", lambda r: r["choices"][0]["message"].update(tool_calls=[{}])),
        ("chat", lambda r: r["choices"][0]["message"].update(function_call={})),
        ("chat", lambda r: r["choices"][0]["message"].update(content={})),
        ("responses", lambda r: r["output"][0].update(status="failed")),
        ("responses", lambda r: r["output"][0].update(content=[{"type": "refusal"}])),
        ("responses", lambda r: r["output"].append({"type": "function_call"})),
        ("responses", lambda r: r["output"].append({"type": "reasoning", "status": "failed"})),
    ],
)
def test_limit_rejects_malformed_and_conflicting_output(api, edit):
    with pytest.raises(Violation, match="unexpected_output"):
        check(api, limit, edit)


@pytest.mark.parametrize("api", ["chat", "responses", "gemini"])
def test_reasoning_only_does_not_explain_visible_text_or_prove_truncation(api):
    def all_thoughts(reply):
        if api == "gemini":
            reply["usageMetadata"].update(candidatesTokenCount=0, thoughtsTokenCount=16)
        else:
            detail = "completion_tokens_details" if api == "chat" else "output_tokens_details"
            reply["usage"][detail] = {"reasoning_tokens": 16}

    def no_visible_text(reply):
        all_thoughts(reply)
        if api == "chat":
            reply["choices"][0]["message"]["content"] = None
        elif api == "responses":
            reply["output"] = [{"type": "reasoning", "status": "incomplete", "summary": []}]
        else:
            reply["candidates"][0]["content"]["parts"][0]["thought"] = True

    with pytest.raises(Violation, match="empty_output_usage"):
        check(api, limit, all_thoughts)
    with pytest.raises(Inconclusive, match="limit_not_observed"):
        check(api, limit, no_visible_text)


@pytest.mark.parametrize(
    "api,edit",
    [
        ("messages", lambda r: r.update(content=[])),
        ("chat", lambda r: r["choices"][0]["message"].update(content="   ")),
        ("responses", lambda r: r.update(output=[])),
        ("gemini", lambda r: r["candidates"][0].pop("content")),
    ],
)
def test_truncation_marker_and_usage_alone_do_not_prove_partial_text(api, edit):
    with pytest.raises(Inconclusive, match="limit_not_observed"):
        check(api, limit, edit)


def test_valid_partial_text_after_thoughts():
    check("messages", limit, lambda r: r["content"].insert(0, {"type": "thinking", "thinking": "a"}))
    check("responses", limit, lambda r: r["output"].insert(0, {"type": "reasoning", "summary": []}))
    check(
        "gemini",
        limit,
        lambda r: r["candidates"][0]["content"]["parts"].insert(0, {"text": "a", "thought": True}),
    )
