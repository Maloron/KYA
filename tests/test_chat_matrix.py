"""Model-specific Chat restrictions apply only to exact pairs in a chosen catalog."""

import json

import pytest

from kya import Catalog, Target, demo, load_catalog, matrix_report, plan, profile, run_suite, sync
from kya.__main__ import main

ONLY_RESPONSES = ("gpt-5.3-codex", "gpt-5.4-pro")
NONE = ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-sol")
ASTRA = "gpt-6-astra"
CASES = profile("extended")
TOOLS = {
    "tool.json",
    "tool.sse",
    "no_tool.json",
    "no_tool.sse",
    "auto.json",
    "required.json",
    "refs.json",
    "refs.sse",
    "parallel.json",
    "parallel.sse",
}


def exercise(targets, catalog, *, reference=None):
    seen = []

    def send(request):
        seen.append(request)
        return demo.transport(request)

    budget = plan(targets, CASES, catalog=catalog)
    result = run_suite(
        targets,
        dict.fromkeys(budget["targets"], send),
        scenarios=CASES,
        max_calls=budget["max_calls"],
        catalog=catalog,
        reference=reference,
    )
    assert result["plan"] == budget
    assert result["calls"] == len(seen) == budget["max_calls"]
    assert all(r["status"] in ("PASS", "SKIPPED") for r in result["rows"])
    return result, seen


@pytest.mark.parametrize("model", [*ONLY_RESPONSES, ASTRA, *NONE])
def test_native_gateway_and_responses_are_separate(model):
    targets = [
        Target("origin", "chat", model),
        Target("gateway", "chat", model, gateway_chat=True),
        Target("responses", "responses", model),
    ]
    report, seen = exercise(targets, load_catalog(), reference="origin")
    plans = report["plan"]["by_target"]
    assert set(plans["responses"]["run"]) >= TOOLS | {"text.json", "text.sse"}
    assert set(plans["gateway"]["run"]) >= TOOLS | {"text.json", "text.sse"}
    assert "chat_policy" not in plans["responses"]
    assert "gateway_chat" not in plans["origin"] and plans["gateway"]["gateway_chat"] is True
    if model in ONLY_RESPONSES:
        assert not plans["origin"]["run"] and plans["origin"]["max_calls"] == 0
        assert set(plans["origin"]["skip"].values()) == {"excluded/native_chat"}
        assert all(req.target.name != "origin" for req in seen)
    if model == ASTRA:
        assert "text.sse" in plans["origin"]["run"]
        assert all(plans["origin"]["skip"][case] == "excluded/native_chat_tools" for case in TOOLS)
        assert all(req.body.get("reasoning_effort") != "none" for req in seen)
        assert all(req.body.get("reasoning", {}).get("effort") != "none" for req in seen)
    for row in report["rows"]:
        if row["target"] == "gateway":
            comparable = row["scenario"] in plans["origin"]["run"]
            assert row["comparison"] == ("PASS" if comparable else "NOT_COMPARABLE")
    for req in seen:
        if req.target.api == "responses":
            assert "reasoning_effort" not in req.body
        elif req.scenario in TOOLS:
            assert req.body.get("reasoning_effort") == ("none" if model in NONE else None)
        elif not req.scenario.startswith("reasoning"):
            assert "reasoning_effort" not in req.body


@pytest.mark.parametrize("model", NONE)
def test_effort_is_set_on_every_tool_turn_without_changing_shared_probes(model):
    targets = [Target("a", "chat", model)]
    _, checked = exercise(targets, load_catalog())
    report, original = exercise(targets, None)
    assert "catalog" not in report["plan"]
    assert len(checked) == len(original) == 39
    expected = {(c.name, turn) for c in CASES if c.name in TOOLS for turn in range(1, c.calls + 1)}
    for requests, effort in ((checked, "none"), (original, None)):
        probes = [req for req in requests if req.scenario in TOOLS]
        assert {(r.scenario, r.turn) for r in probes} == expected
        assert all(r.body.get("reasoning_effort") == effort for r in probes)
        assert all(r.body["tool_choice"] == "none" for r in probes if r.scenario.startswith("no_tool"))


@pytest.mark.parametrize("model", [*ONLY_RESPONSES, ASTRA])
def test_gateway_compatibility_is_opt_in_and_does_not_infer_aliases(model):
    targets = [
        Target("candidate", "chat", model),
        Target("alias", "chat", "openai/" + model, gateway_chat=True),
    ]
    info = plan(targets, catalog=load_catalog())["by_target"]
    assert "tool.json" in info["candidate"]["skip"]
    assert set(info["alias"]["skip"].values()) == {"unknown_model"}
    assert plan(targets[:1])["max_calls"] == 8
    with pytest.raises(ValueError):
        plan(targets)


def chat_row():
    return next(
        row for row in load_catalog().document()["models"] if row["api"] == "chat" and row["id"] == NONE[0]
    )


@pytest.mark.parametrize(
    "override",
    [
        {"api": "responses"},
        {"chat_policy": "other"},
        {"chat_policy": None},
        {"chat_policy": []},
        {"check": ["text", "reasoning", "reasoning_off"]},
        {"check": ["text", "reasoning", "tools", "choice"]},
    ],
)
def test_invalid_chat_policy_is_rejected(override):
    with pytest.raises(ValueError):
        Catalog.read({"format": "kya.models/1", "models": [chat_row() | override]})


def test_policy_is_visible_in_matrix_diff_and_native_sync_preserves_it():
    original = chat_row()
    before = {"format": "kya.models/1", "models": [original]}
    without = original.copy()
    del without["chat_policy"]
    after = {**before, "models": [without]}
    for a, b in ((before, after), (after, before)):
        changes = matrix_report.diff(a, b)
        assert set(changes[0]["fields"]) == {"chat_policy"}
        assert "tools_effort_none" in matrix_report.changes(changes)
    assert "reasoning_effort=none" in matrix_report.markdown(before)
    rules = load_catalog()
    snapshot = {NONE[0]: {"litellm_provider": "openai", "mode": "chat"}}
    candidate, report = sync.review(rules, json.dumps(snapshot).encode(), as_of="2026-12-22")
    assert candidate == rules and not report["changed"]
    assert not any(row["api"] == "chat" and row["id"] in ONLY_RESPONSES for row in report["missing"])


def test_offline_gateway_cli_and_explicit_effort_are_visible(capsys):
    args = ["--model", ONLY_RESPONSES[0], "--api", "chat", "--matrix", "--gateway-chat"]
    assert main(["plan", *args, "--target", "gateway"]) == 0
    assert "проверяем совместимость" in capsys.readouterr().out
    assert main(["suite", *args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["suite"]["calls"] == 8
    assert main(["live", "--api", "chat", "--model", NONE[0], "--matrix", "--case", "auto.json"]) == 0
    assert "reasoning_effort=none" in capsys.readouterr().out
