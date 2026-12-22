import json
from types import SimpleNamespace

import pytest

from kya import DEFAULTS, Reply, Scenario, Target, Violation, bind_http, contract, demo, plan, run_suite
from kya.__main__ import main
from kya.common import parse_json

REF = Target("ref", "chat", "model-a")
ALT = Target("alt", "chat", "model-a")


def compare(candidate, reference=demo.transport, target=ALT):
    return run_suite([REF, target], {"ref": reference, "alt": candidate}, reference="ref", max_calls=16)


@pytest.mark.parametrize("api", contract.APIS)
def test_complete_suite_uses_transport_and_only_reports_summary(api):
    target = Target("test", api, "model-a")
    calls = []

    def adapter(req):
        calls.append(req)
        assert req.target is target
        if api == "gemini":
            assert "stream" not in req.body and "model" not in req.body
        else:
            assert req.body.get("stream", False) == req.stream
            assert req.body["model"] == "model-a"
        return demo.transport(req)

    result = run_suite([target], {"test": adapter}, max_calls=8)
    assert len(result["rows"]) == 6 and {r["status"] for r in result["rows"]} == {"PASS"}
    assert len(calls) == result["calls"] == 8
    assert len([req for req in calls if req.stream and req.turn == 2]) == 1
    assert "lookup_order" not in repr(calls) + json.dumps(result)
    assert "KYA_OK" not in json.dumps(result)


def test_same_contract_finds_second_turn_error_without_attributing_outage():
    def candidate(req):
        if req.turn == 2 and req.stream:
            return Reply(200, "text/event-stream", 'data: {"error":"private"}\n\n')
        return demo.transport(req)

    result = compare(candidate)
    failures = [r for r in result["rows"] if r.get("comparison") != "PASS" and r["target"] == "alt"]
    assert len(failures) == 1
    r = failures[0]
    assert (r["scenario"], r["reason"], r["comparison"], r["http"]) == (
        "tool.sse",
        "invalid_stream",
        "CANDIDATE_FAILED",
        [200, 200],
    )
    assert "private" not in repr(result)
    for result in (compare(candidate, lambda _: Reply(429, "", "")), compare(lambda _: Reply(502, "", ""))):
        assert {r["comparison"] for r in result["rows"] if r["target"] == "alt"} == {"INCONCLUSIVE"}


def test_incompatible_pairs_are_not_compared():
    for t in (Target("alt", "messages", "model-a"), Target("alt", "chat", "model-b")):
        rows = compare(demo.transport, target=t)["rows"]
        assert {r["comparison"] for r in rows if r["target"] == "alt"} == {"NOT_COMPARABLE"}


def test_limit_and_configuration_checked_before_any_sends():
    calls = []
    send = lambda r: calls.append(r)
    for kwargs in ({"max_calls": 15}, {"max_calls": True}, {"max_calls": 16, "reference": "unknown"}):
        with pytest.raises(ValueError):
            run_suite([REF, ALT], {"ref": send, "alt": send}, **kwargs)
    with pytest.raises(ValueError):
        run_suite([REF, ALT], {"ref": send}, max_calls=16)
    with pytest.raises(ValueError):
        plan([REF, REF])
    with pytest.raises(ValueError):
        plan([REF], [DEFAULTS[0], DEFAULTS[0]])
    assert not calls


def test_http_binding_uses_bound_methods_and_stream_choice():
    counts = []

    def post(*, json):
        counts.append(json.get("stream"))
        return SimpleNamespace(
            status_code=200,
            headers={"Content-Type": "application/json; charset=utf-8"},
            content=b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"KYA_OK"}}]}',
        )

    def stream_post(*, json):
        counts.append(json.get("stream"))
        return SimpleNamespace(status_code=429, headers={}, content=b"should-never-be-shown")

    report = run_suite(
        [ALT], {"alt": bind_http(post, stream_post=stream_post)}, max_calls=2, scenarios=DEFAULTS[:2]
    )
    assert counts == [None, True]
    assert [r["status"] for r in report["rows"]] == ["PASS", "INCONCLUSIVE"]
    assert "should-never-be-shown" not in str(report)


def test_exceptions_cannot_leak_or_create_a_success():
    def broken(_):
        raise RuntimeError("private content")

    r = compare(broken)
    assert "private" not in repr(r)
    assert all(row["reason"] == "transport_error" for row in r["rows"] if row["target"] == "alt")


def test_custom_scenario_is_bounded():
    def custom(api, model, send):
        send({"model": model})
        send({"model": model})

    scenario = Scenario("extension", 1, custom)
    result = run_suite([REF], {"ref": demo.transport}, scenarios=[scenario], max_calls=1)
    assert result["rows"][0]["reason"] == "call_limit" and result["calls"] == 1


@pytest.mark.parametrize("api", contract.APIS)
def test_tool_replay_rejects_lost_tool_schema(api):
    doc = demo.simulate(api, True)
    assert contract.replay(doc)["status"] == "PASS"
    doc["second_request"].pop("tools")
    with pytest.raises(Violation, match="changed_tools"):
        contract.replay(doc)


def test_store_and_error_envelope():
    doc = demo.simulate("responses")
    doc["second_request"]["store"] = True
    with pytest.raises(Violation, match="changed_store"):
        contract.replay(doc)
    doc = demo.simulate("chat", True)
    doc["first"]["error"] = {"message": "hidden"}
    with pytest.raises(Violation, match="upstream_error"):
        contract.replay(doc)


@pytest.mark.parametrize("raw", ['{"x":{"a":1,"a":2}}', '{"x":NaN}', '{"x":1e309}', "[Infinity]"])
def test_json_duplicates_and_nonfinite(raw):
    with pytest.raises(ValueError):
        parse_json(raw)


def test_duplicate_tool_arguments_fail():
    doc = demo.simulate("chat")
    fn = doc["first"]["choices"][0]["message"]["tool_calls"][0]["function"]
    fn["arguments"] = '{"order_id":"shadow",' + fn["arguments"][1:]
    with pytest.raises(Violation, match="invalid_arguments"):
        contract.replay(doc)


def test_cli_plan_and_suite(capsys):
    assert (
        main(
            ["plan", "--api", "chat", "--model", "model-a", "--target", "ref", "--target", "alt", "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["plan"]["max_calls"] == 16
    assert main(["suite", "--json"]) == 0
    suite = json.loads(capsys.readouterr().out)["suite"]
    assert suite["calls"] == 32 and len(suite["rows"]) == 24
