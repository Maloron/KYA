"""Use the live report builder with only local, synthetic transports."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import Reply, Target, acceptance, baseline, demo, live, load_catalog, profile
from kya.__main__ import load, main

EXAMPLE = Path(__file__).parents[1] / "acceptance.example.json"


def config(**extra):
    return {
        "format": acceptance.FORMAT,
        "api": "responses",
        "model": "gpt-5.4-mini",
        "target": "candidate",
        "required": ["text.json"],
        "promised": [],
        **extra,
    }


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setattr(live, "_key", lambda *_: pytest.fail("unexpected request for credentials"))

    def build(
        *names,
        api="responses",
        model="gpt-5.4-mini",
        compare=False,
        matrix=False,
        stream="strict",
        gateway_chat=False,
        tag=None,
        cap=2048,
        transport=demo.transport,
    ):
        monkeypatch.setattr(live, "_post", lambda req, *_: transport(req))
        cases = tuple(s for s in profile("extended") if not names or s.name in names)
        targets = [Target("reference", api, model)] if compare else []
        targets.append(Target("candidate", api, model, stream, gateway_chat=gateway_chat))
        sessions = {t.name: live._Session(None, None, cap) for t in targets}
        args = SimpleNamespace(max_calls=100, compare=compare)
        data = live._execute(args, cases, targets, sessions, load_catalog() if matrix else None)
        gateway = SimpleNamespace(host="local.example", port=443, path="/", model="private-alias")
        return {
            **data,
            "api": api,
            "model": model,
            "sent": True,
            "run": baseline.stamp(tag, gateway),
            "limits": {case.name: live.FIXED.get(case.name.partition(".")[0], cap) for case in cases},
        }

    return build


@pytest.mark.parametrize("api", ["chat", "messages", "responses", "gemini"])
def test_every_case_including_expected_rejection_and_overlap(report, api):
    doc = report(api=api)
    names = list(doc["plan"]["scenarios"])
    result = acceptance.evaluate(config(api=api, required=names, promised=["reject_limit.json"]), doc)
    assert result["verdict"] == "PASS"
    assert result["required"]["counts"]["PASS"] == len(result["rows"]) == len(names)
    assert result["promised"]["counts"]["PASS"] == 1
    assert result["rows"][0]["promised"] == "NOT_REQUIRED"


def test_independent_claims_one_side_only_and_fail_dominates_missing(report):
    def broken(req):
        if req.target.name == "candidate" and req.scenario == "tool.sse":
            return Reply(200, "text/event-stream", "private-body")
        return demo.transport(req)

    doc = report("text.json", "tool.sse", compare=True, transport=broken)
    settings = config(promised=["tool.sse", "pdf.json"])
    result = acceptance.evaluate(settings, doc)
    assert result["verdict"] == result["promised"]["verdict"] == "FAIL"
    assert result["required"]["verdict"] == "PASS"
    assert result["promised"]["counts"] == {"FAIL": 1, "PASS": 0, "INCONCLUSIVE": 1}
    assert [r["reason"] for r in result["rows"]] == ["passed", "failed", "missing"]
    assert "private" not in acceptance.describe(result)
    settings.update(target="reference", promised=["tool.sse"])
    assert acceptance.evaluate(settings, doc)["verdict"] == "PASS"
    settings.update(target="candidate", promised=[])
    assert acceptance.evaluate(settings, doc)["verdict"] == "PASS"
    assert acceptance.evaluate(config(required=[], promised=["tool.sse"]), doc)["verdict"] == "FAIL"


@pytest.mark.parametrize("name", ["tool.sse", "parallel.sse", "refs.sse"])
def test_messages_tool_format_is_separate_from_acceptance(report, name):
    def peer(req):
        reply = demo.transport(req)
        if req.target.name == "candidate" and req.turn == 1:
            return Reply(reply.status, reply.content_type, reply.body.replace(', "input": {}', ""))
        return reply

    doc = report(name, api="messages", compare=True, transport=peer)
    for row in doc["rows"]:
        row["hint"] = "private"
    rules = config(api="messages", required=[name], promised=[name])
    result = acceptance.evaluate(rules, doc)
    (check,) = result["rows"]
    assert check["required"] == check["promised"] == result["verdict"] == "PASS"
    assert check["reason"] == "passed" and check["tool_input_format"] == "missing"
    text = acceptance.describe(result)
    assert "Предупреждение" in text and "нет поля `input`" in text
    assert "private" not in json.dumps(result) + text

    reference = acceptance.evaluate(dict(rules, target="reference"), doc)
    assert reference["rows"][0]["tool_input_format"] == "object"
    assert "содержит объект" in acceptance.describe(reference)
    assert "Предупреждение" not in acceptance.describe(reference)
    other = acceptance.evaluate(dict(rules, route_tag="other"), doc)
    assert "tool_input_format" not in other["rows"][0]


@pytest.mark.parametrize(
    "value,reason,codes,verdict",
    [
        ("invalid", "invalid_stream", [200], "FAIL"),
        ("missing", "wrong_receipt", [200, 200], "FAIL"),
        ("missing", "http_unavailable", [200, 429], "INCONCLUSIVE"),
    ],
)
def test_messages_tool_format_does_not_hide_failures(report, value, reason, codes, verdict):
    doc = report("tool.sse", api="messages")
    doc["calls"] = len(codes)
    doc["rows"][0].update(
        status=verdict, reason=reason, calls=len(codes), http=codes, tool_input_format=value
    )
    result = acceptance.evaluate(config(api="messages", required=["tool.sse"]), doc)
    assert result["rows"][0]["tool_input_format"] == value
    assert result["verdict"] == verdict
    text = acceptance.describe(result)
    assert "Проверка пройдена" not in text and "`input`" in text


def test_legacy_messages_report_has_no_inferred_tool_format(report):
    doc = report("tool.sse", api="messages")
    doc["run"]["contract"] = "kya.checks/1"
    doc["rows"][0].pop("tool_input_format", None)
    result = acceptance.evaluate(config(api="messages", required=["tool.sse"]), doc)
    assert result["verdict"] == "PASS"
    assert "tool_input_format" not in result["rows"][0] and "`input`" not in acceptance.describe(result)
    doc["rows"][0].update(status="FAIL", reason="invalid_stream", calls=1, http=[200])
    doc["calls"] = 1
    result = acceptance.evaluate(config(api="messages", required=["tool.sse"]), doc)
    assert result["verdict"] == "INCONCLUSIVE" and result["rows"][0]["reason"] == "legacy_stream"


@pytest.mark.parametrize(
    "api,name,value",
    [
        ("messages", "tool.sse", "private"),
        ("messages", "parallel.sse", {"private": True}),
        ("messages", "tool.json", "missing"),
        ("messages", "text.sse", "object"),
        ("chat", "tool.sse", "missing"),
    ],
)
def test_unverified_tool_format_is_rejected(report, api, name, value):
    doc = report(name, api=api)
    doc["rows"][0]["tool_input_format"] = value
    with pytest.raises(ValueError) as error:
        acceptance.evaluate(config(api=api, required=[name]), doc)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "code,reason",
    [
        (401, "access"),
        (403, "access"),
        (407, "access"),
        (402, "quota"),
        (429, "quota"),
        (408, "unavailable"),
        (502, "unavailable"),
        (302, "unavailable"),
        (404, "unavailable"),
        (None, "transport"),
    ],
)
def test_unavailable_second_turn_then_skipped(report, code, reason):
    def interrupted(req):
        if req.turn == 2:
            if code is None:
                raise OSError("private-error")
            return Reply(code, "application/json", "private-error")
        return demo.transport(req)

    doc = report("tool.json", "tool.sse", transport=interrupted)
    result = acceptance.evaluate(config(required=["tool.json", "tool.sse"]), doc)
    assert result["verdict"] == "INCONCLUSIVE"
    assert [r["reason"] for r in result["rows"]] == [reason, "stopped"]
    assert "private" not in str(result)


@pytest.mark.parametrize("code", [400, 422])
def test_rejection_depends_on_scenario(report, code):
    def rejected(req):
        return Reply(code, "application/json", '{"error":{"type":"invalid","message":"Unknown model"}}')

    doc = report("text.json", "reject_limit.json", transport=rejected)
    result = acceptance.evaluate(config(promised=["reject_limit.json"]), doc)
    assert result["required"]["verdict"] == "FAIL"
    assert result["promised"]["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"api": "chat"}, "api"),
        ({"model": "gpt-5.4"}, "model"),
        ({"target": "reference"}, "target"),
        ({"route_tag": "other"}, "route"),
        ({"route_tag": "blue", "route_hash": "a" * 64}, "route"),
        ({"settings": {"max_tokens": 128}}, "settings"),
    ],
)
def test_other_binding_cannot_confirm_or_disprove(report, change, reason):
    doc = report("text.json", tag="blue")
    result = acceptance.evaluate(config(**change), doc)
    assert result["verdict"] == "INCONCLUSIVE" and result["rows"][0]["reason"] == reason
    same = config(route_tag="blue", route_hash=doc["run"]["route_hash"])
    matched = acceptance.evaluate(same, doc)
    assert matched["verdict"] == "PASS" and doc["run"]["route_hash"] not in str(matched)
    assert acceptance.evaluate(same, report("text.json"))["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "options,name,settings",
    [
        ({"stream": "litellm"}, "tool.sse", {"stream_profile": "litellm"}),
        ({"api": "chat", "model": "gpt-5.6-sol", "matrix": True}, "tool.json", {"tool_effort": "none"}),
        (
            {"api": "messages", "model": "claude-haiku-5-5", "matrix": True},
            "reasoning.json",
            {"reasoning_mode": "adaptive"},
        ),
    ],
)
def test_only_sensitive_checks_depend_on_settings(report, options, name, settings):
    doc = report("text.json", name, **options)
    rules = config(model=doc["model"], api=doc["api"], promised=[name])
    result = acceptance.evaluate(rules, doc)
    assert result["required"]["verdict"] == "PASS"
    assert result["promised"]["verdict"] == "INCONCLUSIVE"
    assert acceptance.evaluate(dict(rules, settings=settings), doc)["verdict"] == "PASS"


def test_matrix_unknown_excluded_and_inactive_reference(report):
    doc = report(
        "text.json",
        "structured.json",
        model="gpt-5.4-pro",
        api="chat",
        matrix=True,
        compare=True,
        gateway_chat=True,
    )
    rules = config(model=doc["model"], api=doc["api"], promised=["structured.json"])
    result = acceptance.evaluate(rules, doc)
    assert result["promised"]["verdict"] == "INCONCLUSIVE"
    assert [r["reason"] for r in result["rows"]] == ["passed", "excluded"]
    other = acceptance.evaluate(dict(rules, target="reference"), doc)
    assert {r["reason"] for r in other["rows"]} == {"excluded"}
    doc = report("text.json", "refs.json", model="claude-haiku-5-5", api="messages", matrix=True)
    rules = config(model=doc["model"], api=doc["api"], promised=["refs.json"])
    result = acceptance.evaluate(rules, doc)
    assert result["promised"]["verdict"] == "INCONCLUSIVE"
    assert result["rows"][1]["reason"] == "unknown"


def test_unsupported_scenario_redacted_dry_run_and_unknown_version(report):
    doc = report("text.json")
    rules = config(promised=["private-case"])
    result = acceptance.evaluate(rules, doc)
    assert result["verdict"] == "INCONCLUSIVE" and result["required"]["verdict"] == "PASS"
    assert result["rows"][-1]["promised_index"] == 1
    assert "private" not in str(result) + acceptance.describe(result)
    for edit, reason in [
        ({"sent": False}, "not_sent"),
        ({"run": dict(doc["run"], contract="old")}, "version"),
        ({"plan": {"scenarios": {}}}, "no_cases"),
        ({"plan": {"scenarios": {"private-case": 1}}}, "unknown_scenario"),
    ]:
        result = acceptance.evaluate(config(), dict(doc, **edit))
        assert result["verdict"] == "INCONCLUSIVE" and result["rows"][0]["reason"] == reason


@pytest.mark.parametrize(
    "bad",
    [
        {"model": "https://private"},
        {"api": "other"},
        {"unknown": True},
        {"target": "other"},
        {"required": ["text.json", "text.json"]},
        {"promised": "tool.json"},
        {"required": [{}]},
        {"route_hash": "a" * 64},
        {"target": "reference", "route_tag": "a"},
        {"route_tag": "private/a"},
        {"settings": {"extra": "private"}},
        {"settings": {"max_tokens": True}},
        {"settings": {"reasoning_mode": "adaptive"}},
        {"settings": {"tool_effort": "none"}},
        {"target": "reference", "settings": {"stream_profile": "litellm"}},
    ],
)
def test_invalid_rules(report, bad):
    with pytest.raises(ValueError) as error:
        acceptance.evaluate(config(**bad), report("text.json"))
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(sent=1),
        lambda d: d["rows"].append(d["rows"][0]),
        lambda d: d["rows"].pop(),
        lambda d: d["rows"][0].update(calls=True),
        lambda d: d["rows"][1].update(http=[429]),
        lambda d: d["rows"][1].update(status="FAIL", reason="http_unavailable", http=[502]),
        lambda d: d["rows"][1].update(reason="private"),
        lambda d: d["rows"][1].update(model="other"),
        lambda d: d["plan"].update(max_calls=99),
        lambda d: d["plan"]["scenarios"].update({"text.json": True}),
        lambda d: d["plan"]["by_target"]["candidate"]["run"].clear(),
        lambda d: d["plan"]["by_target"]["candidate"].update(chat_policy="anything"),
        lambda d: d["rows"][0].update(content_type={"actual": "missing"}),
        lambda d: d["rows"][0].update(stream_adjustments=[{"turn": 1}]),
        lambda d: d["limits"].update({"usage.json": 123}),
        lambda d: d["run"].update(at="2099-01-01T00:00:00+00:00"),
        lambda d: d["run"].update(route_hash="a" * 64),
    ],
)
def test_contradictory_evidence_fails_closed(report, edit):
    doc = report("text.json", "usage.json", matrix=True, compare=True)
    edit(doc)
    with pytest.raises(ValueError) as error:
        acceptance.evaluate(config(), doc)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("policy", ["gateway_only", "gateway_tools"])
def test_missing_gateway_setting_cannot_pass_native_tool(report, policy):
    doc = report("tool.json", api="chat", model="gpt-5.6-sol", matrix=True)
    doc["plan"]["by_target"]["candidate"]["chat_policy"] = policy
    with pytest.raises(ValueError):
        acceptance.evaluate(config(api="chat", model="gpt-5.6-sol", required=["tool.json"]), doc)


def test_planned_fingerprint_without_evidence(report):
    doc = report("text.json")
    doc["plan"].update(max_calls=4, fingerprint={"available": True, "max_calls": 3, "max_tokens": 2048})
    with pytest.raises(ValueError):
        acceptance.evaluate(config(), doc)


@pytest.mark.parametrize("code", [425, 499])
def test_ambiguous_request_outcomes(report, code):
    doc = report("text.json", transport=lambda _: Reply(code, "application/json", "{}"))
    assert acceptance.evaluate(config(), doc)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "reason,category,outcome",
    [
        ("upstream_error", "unavailable", "upstream"),
        ("upstream_quota", "quota", "quota"),
        ("upstream_request", "insufficient", "request"),
        ("upstream_access", "access", "access"),
        ("upstream_unknown", "insufficient", "unknown"),
        ("invalid_stream", "failed", "contract"),
    ],
)
def test_sse_errors_are_distinct_from_broken_tools(report, reason, category, outcome):
    from kya import monitor

    doc = report("tool.sse")
    row = doc["rows"][0]
    row.update(status="FAIL", reason=reason)
    verdict = acceptance.evaluate(config(required=["tool.sse"]), doc)
    assert verdict["rows"][0]["reason"] == category
    assert verdict["verdict"] == ("FAIL" if category == "failed" else "INCONCLUSIVE")
    assert monitor._outcome(row, None) == outcome


def test_missing_reasoning_mode_cannot_pass(report):
    doc = report("reasoning.json", matrix=True)
    del doc["plan"]["by_target"]["candidate"]["mode"]
    with pytest.raises(ValueError):
        acceptance.evaluate(config(required=["reasoning.json"]), doc)


def test_cli_example_exclusive_output_and_neutral_errors(report, tmp_path, capsys):
    source, target = tmp_path / "report", tmp_path / "out"
    doc = report("text.json", "tool.sse", "structured.json")
    doc["rows"][0].update(hint="private")
    source.write_text(json.dumps(doc), encoding="utf-8")
    cmd = ["acceptance", "--report", str(source), "--config", str(EXAMPLE)]
    assert main(cmd) == 0
    text = capsys.readouterr().out
    assert "PASS" in text and "private" not in text
    assert main([*cmd, "--json", "--out", str(target)]) == 0
    assert main([*cmd, "--json", "--out", str(target)]) == 2
    assert load(target)["verdict"] == "PASS" and "private" not in target.read_text(encoding="utf-8")
    source.write_text('{"private":1,"private":2}', encoding="utf-8")
    assert main(cmd) == 2
    assert "private" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "required,verdict", [([], "NOT_REQUIRED"), (["tool.sse"], "INCONCLUSIVE"), (["text.json"], "FAIL")]
)
def test_cli_never_succeeds_vacuously(report, tmp_path, capsys, required, verdict):
    rules = tmp_path / "rules"
    source = tmp_path / "report"
    rules.write_text(json.dumps(config(required=required)), encoding="utf-8")
    doc = report("text.json", transport=lambda _: Reply(400, "application/json", "{}"))
    source.write_text(json.dumps(doc), encoding="utf-8")
    assert main(["acceptance", "--config", str(rules), "--report", str(source), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == verdict
