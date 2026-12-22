import json
import re
from copy import deepcopy

import pytest

from kya import Reply, Scenario, Target, contract, demo, run_suite
from kya.dialogue import make_check


def cases():
    check = make_check()
    return [Scenario("dialogue.json", 3, check), Scenario("dialogue.sse", 3, check, stream=True)]


def text_reply(req, text):
    reply = demo._text(req.target.api, text, req.stream)
    if req.stream:
        return Reply(200, reply["content_type"], reply["sse"])
    return Reply(200, "application/json", json.dumps(reply))


def history(api, req):
    return req.body[{"responses": "input", "gemini": "contents"}.get(api, "messages")]


@pytest.mark.parametrize("api", contract.APIS)
def test_same_challenge_but_isolated_conversations_and_no_raw_report(api):
    saved = {}
    codes = {"ref": "035799", "alt": "690521"}

    def send(req):
        messages = history(api, req)
        saved[req.target.name, req.stream, req.turn] = deepcopy(messages)
        if req.turn == 1:
            return text_reply(req, codes[req.target.name])
        reply = demo.transport(req)
        messages.clear()  # A transport cannot mutate subsequent turns.
        return reply

    result = run_suite(
        [Target(name, api, "test") for name in codes],
        dict.fromkeys(codes, send),
        reference="ref",
        max_calls=12,
        scenarios=cases(),
    )
    assert result["calls"] == 12
    assert {row["status"] for row in result["rows"]} == {"PASS"}
    assert {row["comparison"] for row in result["rows"] if row["target"] == "alt"} == {"PASS"}
    for (name, stream, turn), messages in saved.items():
        assert len(messages) == 2 * turn - 1
        assert messages[::2] == saved["ref", False, turn][::2]
        if turn > 1:
            assert messages[:-2] == saved[name, stream, turn - 1]
            assert codes[name] in json.dumps(messages[1])
        if turn == 3:
            assert "ACK" in json.dumps(messages[3])
            assert not re.search(r"([AB]-[0-9a-f]{8}|[0-9]{6})", json.dumps(messages[4]))
    assert all(value not in repr(result) for value in codes.values())
    assert not re.search(r"[AB]-[0-9a-f]{8}", repr(result))


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "turn,reason",
    [(1, "invalid_dialogue_code"), (2, "incorrect_value"), (3, "wrong_history_answer")],
)
def test_incorrect_turn_stops_chain_without_disclosing_text(api, stream, turn, reason):
    def send(req):
        return text_reply(req, "private-data") if req.turn == turn else demo.transport(req)

    report = run_suite(
        [Target("a", api, "test")],
        {"a": send},
        max_calls=3,
        scenarios=[cases()[int(stream)]],
    )
    row = report["rows"][0]
    assert (row["status"], row["reason"], row["calls"]) == ("FAIL", reason, turn)
    assert "private-data" not in repr(report)


@pytest.mark.parametrize("api", contract.APIS)
def test_sse_late_error_in_middle_turn_stops_dialogue(api):
    def send(req):
        reply = demo.transport(req)
        if req.turn == 2:
            return Reply(200, reply.content_type, reply.body + 'data: {"type":"error"}\n\n')
        return reply

    row = run_suite([Target("a", api, "test")], {"a": send}, max_calls=3, scenarios=cases()[1:])["rows"][0]
    assert (row["status"], row["reason"], row["calls"]) == ("FAIL", "invalid_stream", 2)


@pytest.mark.parametrize("stream", [False, True])
def test_gemini_retains_segmented_signed_parts(stream):
    parts = [{"text": "432", "thoughtSignature": "synthetic"}, {"text": "109"}]
    captured = []

    def send(req):
        if req.turn == 1:
            msg = {"role": "model", "parts": parts}
            body = {"candidates": [{"content": msg, "finishReason": "STOP"}]}
            if stream:
                return Reply(200, "text/event-stream", demo._sse("gemini", [body])["sse"])
            return Reply(200, "application/json", json.dumps(body))
        captured.append(req.body["contents"][1]["parts"])
        return demo.transport(req)

    report = run_suite(
        [Target("a", "gemini", "test")], {"a": send}, max_calls=3, scenarios=[cases()[int(stream)]]
    )
    assert report["rows"][0]["status"] == "PASS"
    assert captured == [parts, parts]
    assert "synthetic" not in repr(report)


def test_dialogue_preflight_covers_all_three_turns_before_sending():
    calls = []
    with pytest.raises(ValueError, match="call limit"):
        run_suite([Target("a", "chat", "test")], {"a": calls.append}, max_calls=5, scenarios=cases())
    assert not calls


@pytest.mark.parametrize("change,turn", [("model", 1), ("stream", 1), ("prompt", 1), ("prompt", 2)])
def test_peer_rejects_replaced_request_even_when_tags_survive(change, turn):
    def send(request):
        if request.turn == turn:
            if change == "prompt":
                msg = request.body["messages"][-1]
                msg["content"] = re.search(r"[AB]-[0-9a-f]{8}", msg["content"])[0]
            else:
                request.body.pop(change)
        return demo.transport(request)

    report = run_suite([Target("a", "chat", "test")], {"a": send}, max_calls=3, scenarios=cases()[1:])
    assert report["rows"][0]["reason"] == "transport_error" and report["calls"] == turn
