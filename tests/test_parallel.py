import json
from copy import deepcopy

import pytest

from kya import Request, Target, contract, parallel


def _exchange(api, *, change_first=None, change_second=None, stream=False):
    seen = []

    def send(body):
        name = "parallel.sse" if stream else "parallel.json"
        req = Request(Target("local", api, "model"), name, len(seen) + 1, stream, body)
        if req.turn == 2 and change_second:
            change_second(body)
        reply = parallel.demo_reply(req)
        if req.turn == 1 and change_first:
            change_first(reply)
        seen.append((deepcopy(body), deepcopy(reply)))
        return reply

    parallel.check(api, "model", send)
    return seen


def _calls(api, first):
    if api == "messages":
        return [b for b in first["content"] if b["type"] == "tool_use"]
    if api == "chat":
        return first["choices"][0]["message"]["tool_calls"]
    if api == "responses":
        return [o for o in first["output"] if o["type"] == "function_call"]
    return [p["functionCall"] for p in first["candidates"][0]["content"]["parts"]]


def _results(api, second):
    if api == "messages":
        return second["messages"][-1]["content"], "tool_use_id"
    if api == "chat":
        return second["messages"][-2:], "tool_call_id"
    if api == "responses":
        return second["input"][-2:], "call_id"
    return [p["functionResponse"] for p in second["contents"][-1]["parts"]], "id"


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("reverse", [False, True])
def test_two_tools_bind_in_call_order_and_keep_full_history(api, reverse):
    def reorder(first):
        a, b = _calls(api, first)
        left, right = a.copy(), b.copy()
        a.update(right)
        b.update(left)

    (initial, first), (second, final) = _exchange(api, change_first=reorder if reverse else None)
    assert second["tools"] == initial["tools"]
    assert "tool_choice" not in second and "toolConfig" not in second
    names = ["lookup_order", "quote_delivery"]
    if api == "gemini":
        assert "model" not in initial
        assert [f["name"] for f in initial["tools"][0]["functionDeclarations"]] == names
        descriptions = [f["description"] for f in initial["tools"][0]["functionDeclarations"]]
        assert all(descriptions) and len(set(descriptions)) == 2
        assert initial["toolConfig"]["functionCallingConfig"] == {
            "mode": "ANY",
            "allowedFunctionNames": names,
        }
        assert second["contents"][-2] == first["candidates"][0]["content"]
    else:
        assert initial["model"] == second["model"] == "model"
        assert [t.get("function", t)["name"] for t in initial["tools"]] == names
        if api == "messages":
            assert initial["tool_choice"] == {"type": "any", "disable_parallel_tool_use": False}
            assert second["messages"][1]["content"] == first["content"]
        else:
            assert initial["tool_choice"] == "required" and initial["parallel_tool_calls"] is True
            if api == "chat":
                assert second["messages"][1] == first["choices"][0]["message"]
            else:
                assert second["store"] is False
                assert second["input"][1:-2] == first["output"]
    results, key = _results(api, second)
    calls = _calls(api, first)
    assert [r[key] for r in results] == [c["call_id" if api == "responses" else "id"] for c in calls]
    if api == "gemini":
        assert [r["name"] for r in results] == [c["name"] for c in calls]
        codes = [r["response"]["receipt"] for r in results]
    else:
        codes = [r["output" if api == "responses" else "content"] for r in results]
    assert len(set(codes)) == 2 and all(code not in json.dumps(initial) for code in codes)
    contract.finish(api, final, " ".join(codes if reverse else reversed(codes)))


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("stream", [False, True])
def test_swapped_result_ids_do_not_pass(api, stream):
    def cross(second):
        (a, b), key = _results(api, second)
        a[key], b[key] = b[key], a[key]

    with pytest.raises(contract.Violation, match="wrong_receipt"):
        _exchange(api, change_second=cross, stream=stream)


@pytest.mark.parametrize("api", contract.APIS)
def test_opaque_ids_round_trip_verbatim(api, monkeypatch):
    ids = {"quote_delivery": "id-x_z7", "lookup_order": "other-A8"}
    monkeypatch.setattr(parallel, "_DEMO_IDS", ids)
    _, (second, _) = _exchange(api)
    results, key = _results(api, second)
    assert [r[key] for r in results] == list(ids.values())


@pytest.mark.parametrize("api", contract.APIS)
def test_unfinished_first_response_with_two_calls_is_rejected(api):
    def interrupt(first):
        if api == "messages":
            first["stop_reason"] = "max_tokens"
        elif api == "chat":
            first["choices"][0]["finish_reason"] = "length"
        elif api == "responses":
            _calls(api, first)[1]["status"] = "incomplete"
        else:
            first["candidates"][0]["finishReason"] = "MAX_TOKENS"

    with pytest.raises(contract.Violation, match="bad_finish"):
        _exchange(api, change_first=interrupt)


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize(
    "fault,code",
    [
        ("duplicate", "duplicate_call_id"),
        ("empty", "missing_call_id"),
        ("null", "missing_call_id"),
        ("tool", "wrong_tool"),
        ("crossed", "wrong_order"),
        ("schema", "invalid_arguments"),
    ],
)
def test_malformed_pairs_stop_before_second_turn(api, fault, code):
    def corrupt(first):
        a, b = _calls(api, first)
        key = "call_id" if api == "responses" else "id"
        if fault in ("duplicate", "empty", "null"):
            b[key] = {"duplicate": a[key], "empty": " ", "null": None}[fault]
            return
        if api == "chat":
            a, b = a["function"], b["function"]
        if fault == "tool":
            b["name"] = a["name"]
        else:
            field = {"messages": "input", "gemini": "args"}.get(api, "arguments")
            b[field] = a[field] if fault == "crossed" else ("{}" if field == "arguments" else {})

    with pytest.raises(contract.Violation, match=code):
        _exchange(api, change_first=corrupt, change_second=lambda _: pytest.fail("unexpected second turn"))


@pytest.mark.parametrize("count", (1, 2))
def test_gemini_never_invents_missing_ids(count):
    def omit(first):
        for call in _calls("gemini", first)[:count]:
            del call["id"]

    (_, first), (second, _) = _exchange("gemini", change_first=omit)
    assert second["contents"][-2] == first["candidates"][0]["content"]
    results, _ = _results("gemini", second)
    assert all("id" not in r for r in results[:count])
    assert [r["name"] for r in results] == ["quote_delivery", "lookup_order"]


def test_responses_does_not_substitute_item_id_for_missing_call_id():
    def omit(first):
        del _calls("responses", first)[1]["call_id"]

    with pytest.raises(contract.Violation, match="missing_call_id"):
        _exchange("responses", change_first=omit)


def test_one_tool_is_not_parallel():
    with pytest.raises(contract.Violation, match="wrong_item_count"):
        _exchange("chat", change_first=lambda first: _calls("chat", first).pop())


def test_repeated_argument_key_is_not_overwritten():
    def corrupt(first):
        fn = _calls("chat", first)[1]["function"]
        fn["arguments"] = '{"order_id":"shadow",' + fn["arguments"][1:]

    with pytest.raises(contract.Violation, match="invalid_arguments"):
        _exchange("chat", change_first=corrupt)


def test_two_independent_codes_even_if_random_draws_collide(monkeypatch):
    monkeypatch.setattr(parallel.secrets, "token_hex", lambda _: "00" * 8)
    _, (second, _) = _exchange("messages")
    (a, b), _ = _results("messages", second)
    assert a["content"] != b["content"]
