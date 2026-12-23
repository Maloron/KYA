"""Synthetic transports exercise the real live report writer without network access."""

import json
import socket
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from kya import Reply, bank, baseline, demo, live, trust
from kya.__main__ import main

GW = ("--base-url", "https://gateway.example/v1", "--gateway-model", "alternate-alias")
CONTROL = (*GW, "--route-tag", "a")
CANDIDATE = (*GW, "--route-tag", "b")
PAIR = ("--case", "text.json", "--case", "text.sse")


@pytest.fixture
def run(monkeypatch, capsys):
    def post(req, endpoint, *_):
        reply = demo.transport(req)
        if reply.status == 200:
            endpoint.observations["api"].observe({}, b"{}")
        return reply

    for env in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "KYA_GATEWAY_KEY"):
        monkeypatch.setenv(env, "fixture-" + env.lower())
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: pytest.fail("network"))
    monkeypatch.setattr(live, "_post", post)

    def capture(*extra, api="chat", model="gpt-4.1-mini", code=0):
        args = ["live", "--api", api, "--model", model, *extra, "--max-calls", "80", "--json", "--send"]
        assert main(args) == code
        outputs = capsys.readouterr()
        assert "fixture-" not in outputs.out + outputs.err
        assert "gateway.example" not in outputs.out and "alternate-alias" not in outputs.out
        return json.loads(outputs.out)

    return capture


@pytest.mark.parametrize("api", ["chat", "messages", "responses", "gemini"])
def test_extended_every_protocol_and_expected_rejection(run, api):
    args = ("--profile", "extended")
    reports = [run(*args, api=api, model="model-a") for _ in range(3)]
    result = baseline.build(reports)
    assert result["source"] == "official" and len(result["scenarios"]) == 27
    assert all(r["confirmed"] for r in result["scenarios"].values())
    other = run(*GW, *args, api=api, model="model-a")
    assert baseline.assess(result, other)["counts"] == {"MATCH": 27}


def test_gateway_control_does_not_pool_platforms(run):
    a = [run(*CONTROL, "--platform", "azure") for _ in range(3)]
    assert baseline.build(a, gateway_control=True)["platform"] == "azure"
    with pytest.raises(ValueError):
        baseline.build([*a[:2], run(*CONTROL, "--platform", "openai")], gateway_control=True)


def test_gateway_control_rejects_the_official_endpoint(run):
    args = ("--base-url", "https://api.openai.com/v1", "--route-tag", "a", "--compare")
    reports = [run(*args) for _ in range(3)]
    assert baseline.build(reports)["source"] == "official"
    with pytest.raises(baseline.EvidenceError, match="прямым API"):
        baseline.build(reports, gateway_control=True)


def test_gateway_control_accepts_legacy_utc_reports(run):
    docs = [run(*CONTROL) for _ in range(3)]
    for doc in docs:
        doc.pop("hosting")
    docs[0]["run"]["at"] = "2020-01-01T00:00:00Z"
    ref = baseline.build(docs, gateway_control=True)
    assert ref["runs"][0]["at"] == "2020-01-01T00:00:00+00:00"


def test_gateway_control_checks_hosting_across_runs_and_channels(run):
    docs = [run(*CONTROL, "--platform", "azure", "--compare") for _ in range(3)]
    docs[1]["hosting"]["candidate"]["api"].update(signals={"azure.headers": 1}, hint="azure_possible")
    assert "hosting" not in baseline.build(docs, gateway_control=True)
    last = docs[2]
    last["plan"]["fingerprint"] = {"available": True, "model": last["model"], "max_calls": 6}
    last["plan"]["max_calls"] += 6
    last["scores"] = [{"model": last["model"], "tag": t, "statuses": [200] * 3} for t in ("a", "reference")]
    last["calls"] += 6
    last["hosting"]["reference"]["fingerprint"]["http_200"] = 3
    last["hosting"]["candidate"]["fingerprint"].update(
        http_200=3, signals={"bedrock.message_id": 1}, hint="bedrock_possible"
    )
    assert baseline._hosting(docs, "reference") == "unknown"
    assert baseline._hosting(docs, "candidate") == "conflicting"
    with pytest.raises(baseline.EvidenceError, match="площадки"):
        baseline.build(docs, gateway_control=True)
    docs[1].pop("hosting")
    with pytest.raises(baseline.EvidenceError, match="площадки"):
        baseline.build(docs, gateway_control=True)
    last["hosting"]["candidate"]["fingerprint"]["http_200"] = 2
    with pytest.raises(ValueError):
        baseline._hosting(docs, "candidate")


def test_only_independent_official_runs_are_accepted_by_default(run):
    a, b, c = run(), run(), run()
    for reports in (
        [a, b],
        [a, b, deepcopy(a)],
        [a, b, run(*GW)],
        [a, b, run(model="another")],
        [a, b, run(api="responses")],
        [a, b, run(*PAIR)],
        [a, b, run("--max-tokens", "256")],
    ):
        with pytest.raises(ValueError):
            baseline.build(reports)
    assert baseline.build([a, b, c])["scenarios"]["text.json"]["confirmed"]


def test_explicit_chat_tool_effort_is_not_a_default_mode_baseline(run):
    options = ("--profile", "basic", "--model", "gpt-5.6-sol")
    reports = [run(*options, "--matrix") for _ in range(3)]
    reference = baseline.build(reports)
    with pytest.raises(ValueError):
        baseline.build([*reports[:2], run(*options)])
    explicit = run(*GW, *options, "--matrix")
    assert baseline.assess(reference, explicit)["counts"] == {"MATCH": 6}
    default = run(*GW, *options)
    assert baseline.assess(reference, default)["counts"] == {"MATCH": 2, "NOT_COMPARABLE": 4}


@pytest.mark.parametrize(
    "value", ["nosend", "legacy", "protocol", "calls", "code", "future", "wrong_row", "repeat"]
)
def test_untrusted_or_incomplete_rows_are_not_evidence(run, value):
    reports = [run() for _ in range(3)]
    r = reports[1]
    if value == "nosend":
        r["sent"] = False
    if value == "legacy":
        r.pop("run")
    if value == "protocol":
        r["run"]["contract"] = "old"
    if value == "calls":
        r["rows"][0]["calls"] = False
    if value == "code":
        r["rows"][0]["http"] = [400]
    if value == "future":
        r["run"]["at"] = "2101-12-01T10:00:00+00:00"
    if value == "wrong_row":
        r["rows"][0]["api"] = "gemini"
    if value == "repeat":
        r["rows"] *= 2
    with pytest.raises(ValueError):
        baseline.build(reports)


def test_control_is_explicit_and_never_promoted_to_original(run):
    known = [run(*CONTROL) for _ in range(3)]
    with pytest.raises(ValueError):
        baseline.build(known)
    for wrong in (GW, CANDIDATE, ("--base-url", "https://another.example/v1", "--route-tag", "a")):
        with pytest.raises(ValueError):
            baseline.build(known[:2] + [run(*wrong)], gateway_control=True)
    ref = baseline.build(known, gateway_control=True)
    assert ref["source"] == "gateway" and ref["route_tag"] == "a"
    assert "alternate-alias" not in str(ref) and "gateway.example" not in str(ref)
    for target in (GW, CONTROL):
        with pytest.raises(ValueError):
            baseline.assess(ref, run(*target))
    another = run(*CANDIDATE)
    with pytest.raises(ValueError):
        baseline.assess(ref, another)
    assert baseline.assess(ref, another, routes_verified=True)["counts"] == {"MATCH": 1}
    with pytest.raises(ValueError):
        baseline.assess({**ref, "source": "official"}, another)
    other_host = run("--base-url", "https://another.example/v1", "--route-tag", "b")
    assert baseline.assess(ref, other_host)["counts"] == {"MATCH": 1}


def test_effective_mode_and_same_endpoint(run):
    case = ["--case", "reasoning.json", "--model", "gpt-5.4"]
    ref = baseline.build([run(*case) for _ in range(3)])
    assert baseline.assess(ref, run(*GW, *case, "--matrix"))["counts"] == {"MATCH": 1}
    with pytest.raises(ValueError):
        baseline.assess(ref, run("--base-url", "https://api.openai.com/v1", *case))


def test_reject_inconsistent_totals_and_http(run):
    ref = baseline.build([run() for _ in range(3)])
    bad = run(*GW)
    with pytest.raises(ValueError):
        baseline.assess(ref, {**bad, "calls": 0})
    for edit in ({"http": []}, {"http": [503], "reason": "http_unavailable"}, {"reason": None}):
        bad["rows"][0].update({"http": [200], "status": "FAIL", "reason": "http_status"}, **edit)
        with pytest.raises(ValueError):
            baseline.assess(ref, bad)


@pytest.mark.parametrize("tag", ["control-sk-example", "bearer-synthetic", "https://bad", "route/private"])
def test_invalid_tag_patterns(tag):
    assert not baseline.valid_tag(tag)


def test_report_pair_extracts_only_reference_and_forbids_reuse(run):
    reports = [run(*GW, "--compare") for _ in range(3)]
    ref = baseline.build(reports)
    assert ref["source"] == "official" and "route_hash" not in ref
    with pytest.raises(ValueError):
        baseline.assess(ref, reports[0])


def test_disabled_thinking_does_not_depend_on_activation_mode(run):
    kwargs = {"api": "messages", "model": "claude-opus-4-6"}
    cases = ["--case", "reasoning.json", "--case", "reasoning_off.json"]
    ref = baseline.build([run("--matrix", *cases, **kwargs) for _ in range(3)])
    result = baseline.assess(ref, run(*GW, *cases, **kwargs))
    assert {r["scenario"]: r["verdict"] for r in result["rows"]} == {
        "reasoning.json": "NOT_COMPARABLE",
        "reasoning_off.json": "MATCH",
    }


def test_switching_auth_does_not_prove_a_different_route(run):
    ref = baseline.build([run(*CONTROL, api="messages") for _ in range(3)], gateway_control=True)
    candidate = run(*CANDIDATE, "--gateway-auth", "bearer", api="messages")
    with pytest.raises(baseline.EvidenceError, match="routes-verified"):
        baseline.assess(ref, candidate)


def test_skip_failure_no_coverage_and_no_untrusted_strings(run, monkeypatch):
    known = [run(*PAIR) for _ in range(3)]

    def error(req, endpoint, *_):
        endpoint.observations["api"].observe({}, b"{}")
        if req.stream:
            return demo.transport(req)
        return Reply(200, "application/json", b'{"error":{"message":"private-body"}}')

    monkeypatch.setattr(live, "_post", error)
    failed = run(*PAIR, code=1)
    result = baseline.build(known[:2] + [failed])
    assert result["scenarios"]["text.json"]["counts"] == {"PASS": 2, "FAIL": 1}
    other = run(*GW, *PAIR, code=1)
    assert baseline.assess(result, other)["counts"] == {"NO_EVIDENCE": 1, "MATCH": 1}
    confirmed = baseline.build(known)
    assert baseline.assess(confirmed, other)["counts"] == {"DIFF": 1, "MATCH": 1}
    monkeypatch.setattr(live, "_post", lambda *_: Reply(429, "text/plain", "private-body"))
    unavailable = run(*GW, *PAIR, code=1)
    assessment = baseline.assess(confirmed, unavailable)
    assert assessment["counts"] == {"INCONCLUSIVE": 1, "NOT_TESTED": 1}
    assert "private-body" not in str([assessment, result, confirmed])


def test_conditions_and_age_must_be_comparable(run):
    ref = baseline.build([run(*PAIR) for _ in range(3)])
    assert baseline.assess(ref, run(*GW, *PAIR, "--stream-profile", "litellm"))["counts"] == {
        "MATCH": 1,
        "NOT_COMPARABLE": 1,
    }
    assert baseline.assess(ref, run(*GW, *PAIR, "--max-tokens", "384"))["counts"] == {"NOT_COMPARABLE": 2}
    assert baseline.assess(ref, run(*GW))["counts"] == {"MATCH": 1, "NOT_TESTED": 1}
    with pytest.raises(ValueError):
        baseline.assess(ref, run(*GW, api="responses"))
    with pytest.raises(ValueError):
        baseline.assess(ref, run(*GW, model="alias"))
    ref["runs"][0]["at"] = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    assert baseline.assess(ref, run(*GW, *PAIR))["counts"] == {"STALE": 2}
    assert baseline.assess(ref, run(*GW, *PAIR), max_age_days=32)["counts"] == {"MATCH": 2}


def test_cli_files_and_rejection_of_replayed_or_untrusted_input(run, tmp_path, capsys):
    files = [str(tmp_path / str(i)) for i in range(5)]
    for i, p in enumerate(files[:4]):
        data = run(*GW) if i == 3 else run()
        data["private"] = "private-body"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f)
    cmd = ["baseline", "--report", *files[:3], "--out", files[4]]
    assert main(cmd) == 0
    assert main(cmd) == 2
    cmd = ["assess", "--baseline", files[4], "--report", files[3]]
    assert main(cmd) == 0
    out = capsys.readouterr()
    assert "MATCH" in out.out and "private-body" not in out.out + out.err
    assert "private-body" not in (tmp_path / "4").read_text(encoding="utf-8")
    assert main([*cmd, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"] == {"MATCH": 1}
    (tmp_path / "4").write_text("private-body", encoding="utf-8")
    assert main(cmd) == 2
    assert "private-body" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [("--route-tag", "control"), (*GW, "--route-tag", "http://host"), (*GW, "--route-tag", "sk-example")],
)
def test_bad_tags_fail_before_any_requests(run, args, monkeypatch):
    monkeypatch.setattr(live, "_post", lambda *_: pytest.fail("sent"))
    assert main(["live", "--api", "chat", "--model", "example", *args, "--send"]) == 2


def _tool_report(run, *args):
    return run(*args, "--case", "tool.sse", api="messages", model="model-a")


def test_tool_format_is_visible_but_does_not_change_matches(run, monkeypatch):
    transport = demo.transport

    def omit_input(req):
        reply = transport(req)
        return Reply(reply.status, reply.content_type, reply.body.replace(', "input": {}', ""))

    normal = _tool_report(run)
    monkeypatch.setattr(demo, "transport", omit_input)
    ref = baseline.build([normal, _tool_report(run), _tool_report(run)])
    candidate = _tool_report(run, *CANDIDATE)
    result = baseline.assess(ref, candidate)
    row = result["rows"][0]
    assert row["verdict"] == "MATCH" and row["tool_input_format"] == "missing"
    assert row["reference_tool_input_formats"] == {"object": 1, "missing": 2}
    assert "Предупреждение" in baseline._markdown(result)
    data = bank.build(baselines=[ref])
    assert "2 из 3" in bank.describe(bank.compare(data, [candidate]))
    decision = trust.assess(data, [candidate])
    assert decision["api_checks"]["status"] == "MATCH"
    assert decision["api_checks"]["tool_input_formats"] == {"tool.sse": {"missing": 1}}
    assert "Предупреждение" in trust.describe(decision)
    candidate["rows"][0].update(status="FAIL", reason="wrong_receipt")
    assert trust.assess(data, [candidate])["api_checks"]["identity_evidence"] == ["tool.sse"]
    candidate["rows"][0]["reason"] = "wrong_image_answer"
    assert not trust.assess(data, [candidate])["api_checks"]["identity_evidence"]


@pytest.mark.parametrize(
    "form,reason,calls",
    [
        ("invalid", "invalid_arguments", 1),
        ("invalid", "invalid_stream", 2),
        ("missing", "wrong_receipt", 1),
        (None, "invalid_arguments", 1),
        ("missing", "invalid_arguments", 2),
        (None, "wrong_receipt", 2),
    ],
)
def test_impossible_tool_evidence_is_rejected(run, form, reason, calls):
    doc = _tool_report(run, *CANDIDATE)
    doc["calls"] = calls
    row = doc["rows"][0]
    row.update(status="FAIL", reason=reason, calls=calls, http=[200] * calls)
    if form:
        row["tool_input_format"] = form
    else:
        del row["tool_input_format"]
    with pytest.raises(baseline.EvidenceError):
        baseline._observation(doc, "candidate")


@pytest.mark.parametrize(
    "counts,formats",
    [
        ({"PASS": 3}, {"invalid": 3}),
        ({"PASS": 3}, {"missing": 2}),
        ({"SKIPPED": 3}, {"missing": 1}),
        ({"FAIL": 3}, {"unverified": 1}),
        ({"FAIL": 3}, {"invalid": True}),
    ],
)
def test_tool_counts_must_be_consistent_in_both_formats(run, counts, formats):
    ref = baseline.build([_tool_report(run) for _ in range(3)])
    ref["scenarios"]["tool.sse"].update(
        counts=counts, confirmed=counts.get("PASS") == 3, tool_input_formats=formats
    )
    candidate = _tool_report(run, *CANDIDATE)
    with pytest.raises(baseline.EvidenceError):
        baseline.assess(ref, candidate)
    with pytest.raises(baseline.EvidenceError):
        bank.build(baselines=[ref])


@pytest.mark.parametrize(
    "reason,calls", [("wrong_receipt", 1), ("wrong_tool", 2), ("invalid_arguments", 2)]
)
def test_legacy_rejects_impossible_failure_turns(run, reason, calls):
    doc = _tool_report(run, *CANDIDATE)
    doc["run"]["contract"] = "kya.checks/1"
    doc["calls"] = calls
    row = doc["rows"][0]
    del row["tool_input_format"]
    row.update(status="FAIL", reason=reason, calls=calls, http=[200] * calls)
    with pytest.raises(baseline.EvidenceError):
        baseline._observation(doc, "candidate")


def test_old_tool_controls_are_readable_but_ambiguous_failures_require_retest(run):
    docs = [_tool_report(run) for _ in range(3)]
    ref = baseline.build(docs)
    data = bank.build(baselines=[ref])
    candidate = _tool_report(run, *CANDIDATE)
    old = _tool_report(run, *CANDIDATE)
    for doc in [*docs, old]:
        doc["run"]["contract"] = "kya.checks/1"
        del doc["rows"][0]["tool_input_format"]
    old_ref = baseline.build(docs)
    assert baseline.assess(old_ref, candidate)["counts"] == {"MATCH": 1}
    assert baseline.assess(ref, old)["counts"] == {"MATCH": 1}
    with pytest.raises(baseline.EvidenceError):
        baseline.build([*docs, _tool_report(run)])
    with pytest.raises(baseline.EvidenceError):
        bank.compare(data, [candidate, old])
    old["calls"] = 1
    old.pop("hosting")  # Older reports may lack per-response hosting signals.
    old["rows"][0].update(status="FAIL", reason="invalid_stream", calls=1, http=[200])
    assert baseline.assess(ref, old)["counts"] == {"NOT_COMPARABLE": 1}
    assert not trust.assess(data, [old])["api_checks"]["common_failures"]
    assert old["rows"][0]["status"] == "FAIL"
