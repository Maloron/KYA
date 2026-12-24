import json

import pytest

from kya import Reply, Target, contract, demo, load_catalog, parallel, profile, run_suite
from kya.monitor_config import parse

MODELS = (
    "claude-opus-5-5",
    "claude-opus-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
    "claude-fable-5-2",
)


@pytest.mark.parametrize(
    "model", (*MODELS, "claude-fable-5-1", "claude-opus-5.5", "anthropic/claude-sonnet-5.6")
)
def test_explicit_messages_tools_use_auto_and_still_complete_both_turns(model):
    cases = [case for case in profile("extended") if case.name.startswith(("tool.", "parallel.", "refs."))]

    def send(request):
        body = request.body
        assert body["model"] == model
        if request.turn == 2:
            assert "tool_choice" not in body
        elif request.scenario.startswith("parallel."):
            assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": False}
        else:
            assert body["tool_choice"] == {"type": "auto"}
        return demo.transport(request)

    report = run_suite([Target("a", "messages", model)], {"a": send}, scenarios=cases, max_calls=12)
    assert report["calls"] == 12
    assert all(row["status"] == "PASS" for row in report["rows"])


@pytest.mark.parametrize("model", MODELS)
def test_matrix_allows_auto_parallel_but_never_forces_a_tool(model):
    target = Target("a", "messages", model)
    plan, _ = load_catalog().allocation(target, profile("extended"))
    assert {"parallel.json", "parallel.sse", "auto.json"} <= set(plan["run"])
    for case in ("required.json", "tool.json", "tool.sse"):
        assert plan["skip"][case] == "excluded/forced"


@pytest.mark.parametrize("model", ("claude-haiku-5-5", "claude-opus-4-6", "claude-sonnet-5-5-preview"))
def test_other_models_keep_their_original_choice(model):
    assert contract.start("messages", model)["tool_choice"]["type"] == "tool"
    assert parallel._start("messages", model)["tool_choice"]["type"] == "any"


def test_one_tool_is_not_parallel_even_in_auto_mode():
    with pytest.raises(contract.Violation, match="wrong_item_count"):
        parallel.check("messages", "claude-opus-5-5", lambda _: demo.first("messages"))


@pytest.mark.parametrize("broken", [False, True])
def test_only_complete_plain_auto_answers_are_inconclusive(broken):
    cases = [case for case in profile("extended") if case.name.startswith(("tool.", "parallel.", "refs."))]

    def send(request):
        body = demo._text("messages", "No tool", request.stream)
        if request.stream:
            stream = body["sse"]
            return Reply(
                200, body["content_type"], stream.replace("message_stop", "missing") if broken else stream
            )
        if broken:
            body["stop_reason"] = "max_tokens"
        return Reply(200, "application/json", json.dumps(body))

    target = Target("a", "messages", "claude-opus-5-5")
    report = run_suite([target], {"a": send}, scenarios=cases, max_calls=12)
    assert report["calls"] == 6
    for row in report["rows"]:
        if broken:
            assert row["status"] == "FAIL"
        else:
            assert (row["status"], row["reason"]) == ("INCONCLUSIVE", "missing_tool_evidence")


def test_auto_does_not_hide_invalid_arguments_or_force_a_second_turn():
    reply = demo.first("messages")
    reply["content"][0]["input"] = {}
    with pytest.raises(contract.Violation, match="invalid_arguments"):
        contract.run("messages", "claude-opus-5-5", lambda _: reply)
    with pytest.raises(contract.Inconclusive, match="missing_tool_evidence"):
        parallel.check("messages", "claude-opus-5-5", lambda _: demo._text("messages", "No tool", True))


@pytest.mark.parametrize("case", ["tool.sse", "refs.json", "parallel.sse", "auto.json", "required.json"])
def test_monitor_separates_only_changed_messages_probes(monkeypatch, case):
    row = {
        "id": "sample",
        "api": "messages",
        "model": "claude-opus-5-5",
        "case": case,
        "reserve_usd_per_call": "0.01",
        "interval_sec": 60,
    }
    doc = {"daily_budget_usd": "1", "daily_calls": 10, "targets": [row]}
    current = parse(doc).probes[0].signature
    monkeypatch.setattr(contract, "auto_tools_only", lambda _: False)
    previous = parse(doc).probes[0].signature
    assert (current != previous) == (case in ("tool.sse", "refs.json", "parallel.sse"))
