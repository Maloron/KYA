import json
from copy import deepcopy

import pytest

from kya import Reply, Target, contract, demo, plan, profile, run_suite
from kya.__main__ import main

CASES = {s.name: s for s in profile("extended")}


def probe(api, name, adapter=demo.transport):
    scenarios = [CASES[name]]
    target = Target("local", api, "model-a")
    return run_suite([target], {"local": adapter}, max_calls=scenarios[0].calls, scenarios=scenarios)[
        "rows"
    ][0]


@pytest.mark.parametrize("api", contract.APIS)
def test_profile_and_offline_roundtrips(api):
    target = Target("local", api, "model-a")
    assert len(CASES) == 27
    assert plan([target], profile("extended"))["max_calls"] == 39
    for name, case in CASES.items():
        row = probe(api, name)
        assert row["status"] == "PASS", name
        assert row["calls"] == case.calls


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("stream", [True, False])
def test_structured_real_parameter_and_same_schema(api, stream):
    def assert_shape(req):
        body = req.body
        if api == "messages":
            schema = body["output_config"]["format"]["schema"]
        elif api == "chat":
            fmt = body["response_format"]["json_schema"]
            assert fmt["strict"] is True
            schema = fmt["schema"]
        elif api == "responses":
            assert body["text"]["format"]["strict"] is True and body["store"] is False
            schema = body["text"]["format"]["schema"]
        else:
            assert body["generationConfig"]["responseMimeType"] == "application/json"
            schema = body["generationConfig"]["responseJsonSchema"]
        assert schema == contract.SCHEMA and "tools" not in body
        assert req.stream == stream
        return demo.transport(req)

    assert probe(api, "structured." + ("sse" if stream else "json"), assert_shape)["status"] == "PASS"


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize(
    "value,reason",
    [
        ('{"order_id":"T-42","options":{}}', "schema_mismatch"),
        ('{"order_id":"T-42","options":{"delivery":"courier"}}', "incorrect_value"),
        ('{"order_id":"x","order_id":"T-42","options":{"delivery":"pickup"}}', "schema_mismatch"),
        ("\x60\x60\x60json\n{}\x60\x60\x60", "schema_mismatch"),
    ],
)
def test_structured_rejects_bad_nested_data(api, value, reason):
    def bad(_):
        return Reply(200, "application/json", json.dumps(demo._text(api, value, False)))

    row = probe(api, "structured.json", bad)
    assert row["status"] == "FAIL" and row["reason"] == reason


@pytest.mark.parametrize("api", contract.APIS)
def test_reference_schema_kept_for_both_turns(api):
    seen = []

    def record(req):
        seen.append(deepcopy(req.body["tools"]))
        return demo.transport(req)

    assert probe(api, "refs.sse", record)["status"] == "PASS"
    assert len(seen) == 2 and seen[0] == seen[1]
    assert "#/$defs/options" in json.dumps(seen[0])
    assert "$defs" not in json.dumps(contract.start(api, "example"))


@pytest.mark.parametrize("api", contract.APIS)
def test_auto_is_distinct_from_required(api):
    def text(_):
        return Reply(200, "application/json", json.dumps(demo._text(api, "done", False)))

    auto = probe(api, "auto.json", text)
    assert auto["status"] == "INCONCLUSIVE" and auto["calls"] == 1
    assert probe(api, "required.json", text)["status"] == "FAIL"


@pytest.mark.parametrize("api", contract.APIS)
def test_choice_fields(api):
    def record(req):
        if api == "gemini":
            mode = req.body.get("toolConfig", {}).get("functionCallingConfig", {}).get("mode")
            expect = ("AUTO", "ANY")
        elif api == "messages":
            mode = req.body.get("tool_choice", {}).get("type")
            expect = ("auto", "any")
        else:
            mode = req.body.get("tool_choice")
            expect = ("auto", "required")
        if req.turn == 1:
            assert mode == expect[int(req.scenario == "required.json")]
        else:
            assert mode is None
        return demo.transport(req)

    for name in ("auto.json", "required.json"):
        assert probe(api, name, record)["status"] == "PASS"


@pytest.mark.parametrize(
    "http, error, status",
    [
        (200, {}, "FAIL"),
        (403, {}, "INCONCLUSIVE"),
        (429, {}, "INCONCLUSIVE"),
        (502, {}, "INCONCLUSIVE"),
        (400, {}, "FAIL"),
        (400, {"error": {"type": "invalid_request_error", "message": "unknown model"}}, "INCONCLUSIVE"),
        (
            422,
            {
                "error": {
                    "type": "invalid_request_error",
                    "param": "max_tokens",
                    "message": "must be positive",
                }
            },
            "PASS",
        ),
    ],
)
def test_only_expected_rejection_passes(http, error, status):
    assert (
        probe(
            "messages", "reject_limit.json", lambda _: Reply(http, "application/json", json.dumps(error))
        )["status"]
        == status
    )


def test_cli_extended(capsys):
    assert main(["suite", "--profile", "extended", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["profile"] == "extended"
    assert len(data["suite"]["rows"]) == 108 and data["suite"]["calls"] == 156
    assert main(["suite", "--profile", "extended"]) == 0
    report = capsys.readouterr().out
    assert report.count("PASS") == 108
    assert (
        main(
            [
                "plan",
                "--profile",
                "extended",
                "--api",
                "chat",
                "--model",
                "example",
                "--target",
                "a",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["plan"]["max_calls"] == 39


@pytest.mark.parametrize(
    "error",
    [
        {"type": "quota_error", "param": "max_tokens_per_minute", "message": "minimum 10"},
        {
            "type": "invalid_request_error",
            "param": "max_tokens",
            "code": "unsupported_parameter",
            "message": "invalid -1",
        },
        {"type": "invalid_request_error", "message": "max_tokens is not supported"},
        {"type": "invalid_request_error", "param": "max_tokens", "message": "invalid"},
        {"type": "invalid_request_error", "message": "max_tokens_per_minute must be positive"},
    ],
)
def test_unrelated_limit_rejection_is_not_success(error):
    row = probe(
        "messages",
        "reject_limit.json",
        lambda _: Reply(400, "application/json", json.dumps({"error": error})),
    )
    assert (row["status"], row["reason"]) == ("INCONCLUSIVE", "unrelated_rejection")


@pytest.mark.parametrize("case", ["text.json", "reject_limit.json"])
def test_budget_block_is_not_incompatibility(case):
    row = probe("chat", case, lambda _: Reply(402, "application/json", "{}"))
    assert (row["status"], row["reason"]) == ("INCONCLUSIVE", "http_unavailable")


@pytest.mark.parametrize(
    "api,mutate",
    [
        ("chat", lambda j: j["choices"][0]["message"].update(function_call={"name": "other"})),
        ("responses", lambda j: j.update(incomplete_details={"reason": "max_output_tokens"})),
        ("gemini", lambda j: j.update(promptFeedback={"blockReason": "SAFETY"})),
    ],
)
def test_inconsistent_text_cannot_pass_even_when_values_match(api, mutate):
    def conflict(req):
        body = json.loads(demo.transport(req).body)
        mutate(body)
        return Reply(200, "application/json", json.dumps(body))

    assert probe(api, "structured.json", conflict)["status"] == "FAIL"


@pytest.mark.parametrize(
    "api,mutate",
    [
        ("chat", lambda j: j["choices"][0]["message"].update(refusal="blocked")),
        ("responses", lambda j: j["output"][0].update(status="incomplete")),
        ("responses", lambda j: j["output"].append({"type": "web_search_call"})),
        ("messages", lambda j: j["content"].append({"type": "server_tool_use"})),
        (
            "gemini",
            lambda j: j["candidates"][0]["content"]["parts"][0]["functionCall"].update(partialArgs=[]),
        ),
        (
            "gemini",
            lambda j: j["candidates"][0]["content"]["parts"].append({"text": "", "functionResponse": {}}),
        ),
    ],
)
@pytest.mark.parametrize("case", ["refs.json", "parallel.json"])
def test_inconsistent_calls_end_before_second_turn(api, mutate, case):
    def conflict(req):
        body = json.loads(demo.transport(req).body)
        mutate(body)
        return Reply(200, "application/json", json.dumps(body))

    row = probe(api, case, conflict)
    assert (row["status"], row["calls"]) == ("FAIL", 1)


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("name", ["structured.json", "auto.json", "required.json", "refs.json"])
def test_demo_cannot_hide_missing_outgoing_parameters(api, name):
    def strip(req):
        for field in (
            "tools",
            "toolConfig",
            "tool_choice",
            "output_config",
            "response_format",
            "text",
            "generationConfig",
        ):
            req.body.pop(field, None)
        return demo.transport(req)

    assert probe(api, name, strip)["status"] != "PASS"


@pytest.mark.parametrize(
    "detail",
    [
        {"message": "Model chat-1 does not support max_completion_tokens."},
        {"message": "Unknown field: max_completion_tokens=-1"},
        {"message": "Extra inputs are not permitted: max_completion_tokens=-1", "code": "extra_forbidden"},
        {"message": "must be positive", "param": "tools.0.max_completion_tokens"},
    ],
)
def test_unrecognized_fields_are_not_limit_evidence(detail):
    body = json.dumps({"error": {"type": "invalid_request_error", **detail}})
    r = probe("chat", "reject_limit.json", lambda _: Reply(400, "application/json", body))
    assert r["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("case", ["structured.json", "refs.json", "parallel.json"])
def test_contradictory_legacy_call_object_is_rejected(case):
    def adapter(req):
        response = json.loads(demo.transport(req).body)
        response["choices"][0]["message"]["function_call"] = {}
        return Reply(200, "application/json", json.dumps(response))

    assert probe("chat", case, adapter)["status"] == "FAIL"
