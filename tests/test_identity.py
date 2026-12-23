import json
from collections import Counter
from itertools import product

import pytest

from kya import baseline, identity, recheck

MODEL = "claude-opus-5.5"


def score(tag, leader):
    row = {"tag": tag, "model": MODEL, "statuses": [200] * 3}
    if leader is None:
        return dict(row, decision="unscorable", used=0)
    return dict(row, decision="scored", used=3, rank=1 if leader == MODEL else 2, top3=[{"model": leader}])


def report(n, leader=MODEL, *, compare=False):
    sides = ["reference", "candidate"] if compare else ["candidate"]
    calls = len(sides) * 3
    fp = {
        "available": True,
        "model": MODEL,
        "bank": "2025-01-01T00:00:00Z",
        "max_calls": calls,
        "max_tokens": 2048,
    }
    return {
        "sent": True,
        "api": "messages",
        "model": "claude-opus-5-5",
        "plan": {"targets": sides, "scenarios": {}, "max_calls": calls, "fingerprint": fp},
        "scores": ([score("reference", MODEL)] if compare else []) + [score("lab", leader)],
        "fingerprint_skipped": [],
        "run": {
            "format": baseline.LIVE,
            "contract": baseline.CONTRACT,
            "route_tag": "lab",
            "route_hash": "e" * 64,
            "id": f"{n:032x}",
            "at": f"2025-02-01T10:00:{n:02d}+00:00",
        },
        "calls": calls,
        "rows": [],
        "limits": {},
        "reference": None,
    }


def observations(fp=None, api=None):
    return {
        "api": api or {"http_200": 0, "signals": {}, "hint": "unknown"},
        "fingerprint": fp or {"http_200": 3, "signals": {}, "hint": "unknown"},
    }


def test_hosting_clues_do_not_identify_a_model_or_prove_an_endpoint():
    runs = [report(n, "other") for n in range(3)]
    seen = {"http_200": 3, "signals": {"bedrock.tool_id": 1}, "hint": "bedrock_possible"}
    runs[1]["hosting"] = {"candidate": observations(seen)}
    result = identity.summarize(runs)
    assert result["verdict"] == "AMBIGUOUS" and result["alternatives"] == {"other": 3}
    assert "Bedrock" in identity.describe(result)
    for r in runs:
        r["scores"] = [score("lab", MODEL)]
    assert identity.summarize(runs)["verdict"] == "CONSISTENT"
    runs[0]["hosting"] = {
        "candidate": observations({"http_200": 3, "signals": {"azure.filter": 2}, "hint": "azure_possible"})
    }
    assert identity.summarize(runs)["verdict"] == "AMBIGUOUS"


def test_platform_binding_and_unknown_gateway():
    runs = [report(n, "other") for n in range(3)]
    for doc in runs:
        doc["run"]["platform"] = "bedrock"
    result = identity.summarize(runs)
    assert result["verdict"] == "AMBIGUOUS"
    assert result["hosting"]["candidate"] == "unknown"
    followup = plan(*runs)
    assert followup["targets"][0]["action"] == "HOLD"
    assert followup["planned_calls"] == 0
    runs[2]["run"]["platform"] = "anthropic"
    with pytest.raises(ValueError):
        identity.summarize(runs)


@pytest.mark.parametrize(
    "signals", [{"bedrock.tool_id": 4}, {"untrusted": 1}, {"bedrock.tool_id": True}, {}]
)
def test_reject_forged_hints_and_counts(signals):
    doc = report(1)
    doc["hosting"] = {
        "candidate": observations({"http_200": 3, "hint": "bedrock_possible", "signals": signals})
    }
    with pytest.raises(ValueError):
        identity.summarize([doc])


def test_ignore_unscored_samples_and_other_api_calls():
    docs = [combined(n) for n in range(3)]
    seen = {"http_200": 1, "signals": {"bedrock.message_id": 1}, "hint": "bedrock_possible"}
    docs[0]["hosting"] = {
        "reference": observations(api={"http_200": 1, "signals": {}, "hint": "unknown"}),
        "candidate": observations(api=seen),
    }
    doc = report(4, None)
    doc["hosting"] = {"candidate": observations(dict(seen, http_200=3))}
    assert identity.summarize([*docs, doc])["verdict"] == "REPEATED_SIGNAL"
    doc["hosting"]["candidate"]["fingerprint"] = seen
    with pytest.raises(ValueError):
        identity.summarize([doc])


def test_converted_messages_are_not_native_anthropic_controls():
    doc = report(0, "other")
    doc["run"]["platform"] = "openai"
    assert identity.summarize([doc])["verdict"] == "AMBIGUOUS"


def test_header_signal_without_http_success_rejected():
    doc = report(1)
    doc["calls"] = 1
    doc["scores"] = [
        {"tag": "lab", "model": MODEL, "decision": "partial", "used": 0, "http": 429, "statuses": [429]}
    ]
    assert identity.summarize([doc])["unscored"] == 1
    doc["hosting"] = {
        "candidate": observations(
            {"http_200": 1, "hint": "azure_possible", "signals": {"azure.headers": 1}}
        )
    }
    with pytest.raises(ValueError):
        identity.summarize([doc])


def test_three_independent_rankings_versus_correlated_noise():
    """Weight each of the eight possible patterns with a 90/10 leader split."""
    for primary, other, alarms in ((MODEL, "other", 1), ("other", MODEL, 729)):
        weights = Counter()
        for leaders in product((primary, other), repeat=3):
            reports = [report(n, leader) for n, leader in enumerate(leaders)]
            verdict = identity.summarize(reports)["verdict"]
            weights[verdict] += 9 ** leaders.count(primary)
        assert weights.total() == 1000
        assert weights["REPEATED_SIGNAL"] == alarms
        assert weights["AMBIGUOUS"] == 270
    # If all three rankings repeat a single erroneous winner the vote cannot fix it.
    runs = [report(n, "other", compare=True) for n in range(3)]
    for run in runs:
        run["scores"][0] = score("reference", "other")
    assert identity.summarize(runs)["verdict"] == "AMBIGUOUS"


def combined(n=0):
    doc = report(n, "other", compare=True)
    doc.update(reference="reference", calls=8, limits={"text.json": 2048})
    doc["plan"].update(max_calls=8, scenarios={"text.json": 1})
    doc["rows"] = [
        {
            "target": side,
            "model": doc["model"],
            "api": doc["api"],
            "scenario": "text.json",
            "status": "PASS",
            "reason": None,
            "calls": 1,
            "http": [200],
        }
        for side in doc["plan"]["targets"]
    ]
    return doc


@pytest.mark.parametrize(
    "leaders, verdict",
    [
        ([None], "INSUFFICIENT"),
        ([MODEL] * 2, "INSUFFICIENT"),
        ([MODEL] * 3, "CONSISTENT"),
        (["other", None], "SINGLE_SIGNAL"),
        (["other", "other", None], "INSUFFICIENT"),
        (["other"] * 3, "REPEATED_SIGNAL"),
        (["claude-opus-5-5"] * 3, "AMBIGUOUS"),
        (["other"] * 3 + ["third"], "AMBIGUOUS"),
        (["other"] * 3 + [MODEL], "AMBIGUOUS"),
    ],
)
def test_observations_require_unanimity(leaders, verdict):
    runs = [report(n, leader) for n, leader in enumerate(leaders)]
    result = identity.summarize(runs)
    assert result["verdict"] == verdict
    assert result["bank_binding"] == "built_at"
    assert result["runs"] == result["scored"] + result["unscored"] == len(runs)
    assert result["unscored"] == leaders.count(None)
    assert result["top1"] == leaders.count(MODEL)
    assert result["scored"] == result["top1"] + sum(result["alternatives"].values())
    assert identity.summarize(runs[::-1]) == result


def test_disagreement_or_missing_direct_control_blocks_a_signal():
    runs = [report(n, "other", compare=True) for n in range(3)]
    result = identity.summarize(runs)
    assert result["alternatives"] == {"other": 3}
    assert result["scored"] == result["controls"] == result["control_top1"] == 3
    assert result["verdict"] == "REPEATED_SIGNAL"
    runs[1]["scores"][0] = score("reference", "other")
    assert identity.summarize(runs)["verdict"] == "AMBIGUOUS"
    runs[1]["scores"][0] = score("reference", None)
    result = identity.summarize(runs)
    assert result["verdict"] == "INSUFFICIENT" and result["control_missing"] == 1


def test_partial_and_skipped_do_not_count_as_ranked_or_as_each_other():
    partial, skipped = report(1), report(2)
    partial["scores"] = [
        {
            "tag": "lab",
            "model": MODEL,
            "decision": "partial",
            "used": 0,
            "statuses": [200, 429],
            "http": 429,
        }
    ]
    partial["calls"] = 2
    skipped.update(scores=[], fingerprint_skipped=["lab"], calls=1, limits={"text.json": 2048})
    skipped["plan"].update(max_calls=4, scenarios={"text.json": 1})
    skipped["rows"].append(
        {
            "target": "candidate",
            "model": skipped["model"],
            "api": "messages",
            "scenario": "text.json",
            "status": "INCONCLUSIVE",
            "reason": "upstream_error",
            "calls": 1,
            "http": [429],
        }
    )
    result = identity.summarize([report(0, "other"), partial, skipped])
    assert result["verdict"] == "SINGLE_SIGNAL"
    assert result["skipped"] == result["unscored"] == result["scored"] == 1


def test_repeated_id_or_same_instant_with_other_offset_is_a_duplicate():
    a, b = report(0), report(1)
    b["run"]["at"] = "2025-02-01T13:00:00+03:00"
    for pair in ([a, b], [a, a], [a, dict(b, run=dict(report(1)["run"], id=a["run"]["id"]))]):
        with pytest.raises(ValueError):
            identity.summarize(pair)


def test_hashes_must_agree_and_never_appear_in_results():
    a, b = report(1), report(2)
    a["plan"]["fingerprint"]["bank_sha256"] = "b" * 64
    with pytest.raises(ValueError):
        identity.summarize([a, b])
    b["plan"]["fingerprint"]["bank_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        identity.summarize([a, b])
    b["plan"]["fingerprint"]["bank_sha256"] = "b" * 64
    a.update(private="excluded", path="excluded")
    b["scores"][0].update(output="excluded")
    result = identity.summarize([a, b])
    assert result["bank_binding"] == "sha256"
    for private in (a["run"]["id"], "e" * 64, "b" * 64, "excluded"):
        assert private not in json.dumps(result)


@pytest.mark.parametrize(
    "field, value",
    [
        ("sent", 1),
        ("calls", 3.0),
        ("api", "chat"),
        ("model", "wrong-release"),
        ("scores", []),
        ("plan.targets", ["reference"]),
        ("plan.fingerprint.bank", "2024-01-01T00:00:00Z"),
        ("plan.fingerprint.bank_sha256", None),
        ("plan.fingerprint.auth_mode", "private"),
        ("plan.fingerprint.max_tokens", 4096),
        ("plan.fingerprint.max_calls", 3.0),
        ("plan.fingerprint.available", 1),
        ("plan.fingerprint.model", "other"),
        ("run.format", "wrong"),
        ("run.contract", "other"),
        ("run.route_tag", "reference"),
        ("run.route_hash", "a" * 64),
        ("run.same_endpoint", True),
        ("run.id", "private"),
        ("run.at", "private"),
        ("run.at", "2025-02-01T10:00:01"),
        ("run.at", "2500-02-01T10:00:01Z"),
        ("score.statuses", [200, 402, 200]),
        ("score.used", 2),
        ("score.rank", False),
        ("score.top3", [{"model": "sk-private"}]),
        ("score.http", 502),
        ("score.tag", "other"),
    ],
)
def test_no_mixing_or_untrusted_fields_in_errors(field, value):
    doc = report(1)
    row = doc["scores"][0] if field.startswith("score.") else doc
    *keys, key = field.removeprefix("score.").split(".")
    for k in keys:
        row = row[k]
    row[key] = value
    with pytest.raises(ValueError) as error:
        identity.summarize([report(0), doc])
    assert "private" not in str(error.value)


@pytest.mark.parametrize("data", [[], "file", [None], [{}], [{"scores": [score("lab", MODEL)]}]])
def test_requires_tagged_live_reports(data):
    with pytest.raises(ValueError):
        identity.summarize(data)


@pytest.mark.parametrize(
    "bank",
    ["2025-02-01T10:00:02Z", "2024-01-01T12:00:00", "2099-01-01T10:00:00", "2025-02-01T09:00:02-01:00"],
)
def test_bank_requires_known_timezone_and_cannot_postdate_the_observation(bank):
    doc = report(1)
    doc["plan"]["fingerprint"]["bank"] = bank
    with pytest.raises(ValueError):
        identity.summarize([doc])


@pytest.mark.parametrize("name", ["C:/Users/private/file", "D:/private", "file:/private", "a/../private"])
@pytest.mark.parametrize("location", ["declared", "candidate", "reference"])
def test_model_identifiers_do_not_export_paths(name, location):
    doc = report(0, compare=True)
    if location == "declared":
        doc["model"] = doc["plan"]["fingerprint"]["model"] = name
        for row in doc["scores"]:
            row.update(model=name, rank=2)
    else:
        index = 1 if location == "candidate" else 0
        doc["scores"][index].update(top3=[{"model": name}], rank=2)
    with pytest.raises(ValueError) as err:
        identity.summarize([doc])
    assert "private" not in str(err.value)


def test_provider_qualified_model_is_not_a_path():
    name = "provider/model:version"
    assert identity.summarize([report(1, name)])["alternatives"] == {name: 1}


def test_distinguish_missing_and_unplanned_controls():
    missing = combined(1)
    missing["scores"][0] = score("reference", None)
    result = identity.summarize([report(0, "other"), missing, combined(2)])
    assert result["controls"] == result["control_missing"] == result["control_not_planned"] == 1
    assert "не планировалось 1" in identity.describe(result)
    assert result["verdict"] == "INSUFFICIENT"


def test_excluding_a_control_requires_matching_matrix_and_skipped_rows():
    doc = combined()
    doc["scores"].pop(0)
    doc["calls"] = doc["plan"]["max_calls"] = 4
    doc["plan"]["fingerprint"]["max_calls"] = 3
    doc["plan"]["catalog"] = "e" * 64
    info = {"model": doc["model"], "api": doc["api"]}
    doc["plan"]["by_target"] = {
        "reference": dict(info, run=[], skip={"text.json": "unknown_api"}, max_calls=0),
        "candidate": dict(info, run=["text.json"], skip={}, max_calls=1),
    }
    doc["rows"][0].update(status="SKIPPED", calls=0, http=[], reason="unknown_api")
    result = identity.summarize([doc])
    assert result["control_not_planned"] == 1 and result["control_missing"] == 0
    doc["rows"][0].update(status="PASS", calls=1, http=[200], reason=None)
    doc["calls"] += 1
    doc["plan"]["max_calls"] += 1
    with pytest.raises(ValueError):
        identity.summarize([doc])
    doc["plan"]["by_target"]["reference"]["skip"] = {}
    with pytest.raises(ValueError):
        identity.summarize([doc])


@pytest.mark.parametrize("change", [{"model": "other"}, {"api": "chat"}, {"http": [429]}])
def test_direct_api_evidence_must_match(change):
    doc = combined()
    doc["rows"][0].update(change)
    with pytest.raises(ValueError):
        identity.summarize([doc])


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("http", [[429], [503], []])
def test_only_a_stopped_target_skips_its_fingerprint(side, http):
    doc = combined()
    doc["rows"][side].update(status="INCONCLUSIVE", reason="http_unavailable", http=http)
    with pytest.raises(ValueError):
        identity.summarize([doc])
    tag = doc["scores"].pop(side)["tag"]
    doc["calls"] -= 3
    doc["fingerprint_skipped"] = [tag]
    result = identity.summarize([doc])
    assert result["control_missing"] == 1 - side
    assert result["skipped"] == side
    assert result["verdict"] == "INSUFFICIENT"
    doc["rows"][side].update(status="PASS", reason=None, http=[200])
    with pytest.raises(ValueError):
        identity.summarize([doc])


@pytest.mark.parametrize("status", [400, 422])
def test_handled_api_errors_do_not_stop_the_fingerprint(status):
    doc = combined()
    doc["rows"][0].update(status="FAIL", reason="http_status", http=[status])
    assert identity.summarize([doc])["controls"] == 1


def test_no_further_api_calls_on_a_stopped_target():
    doc = combined()
    doc["rows"][0].update(status="INCONCLUSIVE", reason="http_unavailable", http=[429])
    doc["scores"].pop(0)
    doc["fingerprint_skipped"] = ["reference"]
    doc["plan"]["max_calls"] = 10
    doc["plan"]["scenarios"]["no_tool.json"] = 1
    doc["limits"]["no_tool.json"] = 2048
    doc["rows"].extend([dict(row, scenario="no_tool.json") for row in doc["rows"]])
    doc["rows"][2].update(status="SKIPPED", reason="target_stopped", calls=0, http=[])
    doc["calls"] = 6
    assert identity.summarize([doc])["control_missing"] == 1
    doc["rows"][2].update(status="PASS", reason=None, calls=1, http=[200])
    doc["calls"] += 1
    with pytest.raises(ValueError):
        identity.summarize([doc])


def test_combined_budget_and_token_settings_are_bound_to_live():
    doc = combined()
    doc["plan"]["max_calls"] += 1
    with pytest.raises(ValueError):
        identity.summarize([doc])
    doc = combined()
    doc["plan"]["fingerprint"]["max_tokens"] = 12
    with pytest.raises(ValueError):
        identity.summarize([doc])
    doc["plan"]["scenarios"] = {"usage.json": 1}
    for row in doc["rows"]:
        row["scenario"] = "usage.json"
    doc["limits"] = {"usage.json": 128}
    assert identity.summarize([doc])["max_tokens"] == 12
    doc["limits"]["usage.json"] = 12
    with pytest.raises(ValueError):
        identity.summarize([doc])


def paired_run(n, leader=MODEL, *, compare=True):
    doc = report(n, leader, compare=compare)
    doc["plan"]["fingerprint"].update(bank_sha256="b" * 64, auth_mode="native")
    return doc


def plan(*reports, calls=18, budget="0.27"):
    return recheck.plan(
        reports, max_calls=calls, budget_usd=budget, candidate_usd="0.01", reference_usd="0.02"
    )


@pytest.mark.parametrize(
    "compare,n,need", [(True, 1, 2), (True, 2, 1), (True, 3, 0), (False, 1, 3), (False, 3, 3)]
)
def test_budget_for_complete_pairs_only(compare, n, need):
    reports = [paired_run(i, "other", compare=compare) for i in range(n)]
    result = plan(*reports)
    assert result["planned_calls"] == 6 * need
    assert result["planned_reserve_usd"] == f"0.{9 * need:02d}0000"
    if need:
        for kwargs in ({"calls": 6 * need - 1}, {"budget": f"0.{9 * need - 1:02d}9999"}):
            held = plan(*reports, **kwargs)
            assert held["counts"] == {"DEFER": 1} and held["planned_calls"] == 0
    else:
        assert result["targets"][0]["reason"] == "INVESTIGATE"


def test_recheck_does_not_double_count_aliases():
    a, b = [paired_run(i, "other") for i in range(2)]
    b["run"]["route_tag"] = "second"
    b["scores"][1]["tag"] = "second"
    result = plan(a, b)
    assert result["planned_calls"] == 0 and result["counts"] == {"HOLD": 2}
    assert all(r["reason"] == "VERIFY_ALIAS" for r in result["targets"])


@pytest.mark.parametrize("model,api", [("gpt-5.4-pro", "chat"), ("new-model", "messages")])
def test_no_automatic_direct_control_for_unverified_api(model, api):
    a = paired_run(1, "other", compare=False)
    a["model"] = a["plan"]["fingerprint"]["model"] = a["scores"][0]["model"] = model
    a["api"] = api
    a["plan"]["fingerprint"]["auth_mode"] = "bearer"
    result = plan(a)
    assert result["planned_calls"] == 0
    assert result["targets"][0]["reason"] == "VERIFY_REFERENCE"


def test_recheck_shared_cap_is_order_independent_and_redacted():
    a, b, c = [paired_run(i, "other") for i in range(3)]
    c["run"].update(route_tag="second", route_hash="1" * 64)
    c["scores"][1]["tag"] = "second"
    c["note"] = "private-value"
    for docs in ((a, b, c), (c, b, a)):
        result = plan(*docs, budget="0.20")
        assert result["planned_calls"] == 6 and result["remaining_usd"] == "0.110000"
        assert result["targets"][0]["route_tag"] == "lab"
        assert result["counts"] == {"PLAN": 1, "DEFER": 1}
        for fragment in ("private-value", "b" * 64, "1" * 64, a["run"]["id"]):
            assert fragment not in json.dumps(result) + recheck.describe(result)
    c["run"]["id"] = a["run"]["id"]
    with pytest.raises(ValueError):
        plan(a, b, c)


def test_no_paid_plan_for_ambiguous_mixed_or_unknown_evidence():
    a = paired_run(1, "other")
    for reports in (
        [absent(1)],
        [report(1, "other")],
        [paired_run(1)],
        [paired_run(1, None)],
        [a, paired_run(2)],
        [a, paired_run(2, None)],
        [a, paired_run(2, "other", compare=False)],
    ):
        result = plan(*reports)
        assert result["planned_calls"] == 0 and result["counts"] == {"HOLD": 1}
    b = paired_run(2, "other")
    b["scores"][0] = score("reference", None)
    assert plan(a, b)["targets"][0]["reason"] == "CHECK_INCOMPLETE"
    b["run"]["route_hash"] = "f" * 64
    with pytest.raises(ValueError):
        plan(a, b)


@pytest.mark.parametrize("budget", [0.2, "0", "0.0000001", "1e1", "NaN", "-1", True])
def test_invalid_recheck_budget(budget):
    with pytest.raises(ValueError):
        plan(paired_run(1), budget=budget)


def test_recheck_cli_uses_only_saved_reports(tmp_path, capsys):
    from kya.__main__ import main

    path = tmp_path / "report.json"
    path.write_text(json.dumps(paired_run(1, "other")))
    args = [
        "recheck",
        "--report",
        str(path),
        "--max-calls",
        "18",
        "--budget-usd",
        "0.27",
        "--candidate-usd",
        "0.01",
        "--reference-usd",
        "0.02",
    ]
    assert main(args + ["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["planned_calls"] == 12
    assert main(args) == 0 and "COMPLETE_PAIRS" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(args + ["--send"])
    assert exc.value.code == 2


def test_unrelated_controls_do_not_support_a_change():
    before = [paired_run(n) for n in range(3)]
    current = [paired_run(n, "other", compare=False) for n in range(3, 6)]
    current.extend(paired_run(n, None) for n in range(6, 9))
    result = identity.summarize(current, before=before)
    assert result["verdict"] == "REPEATED_SIGNAL"
    assert result["controls"] == result["control_top1"] == result["scored"] == 3
    assert result["paired"] == result["paired_top1"] == 0
    assert result["change"] == "INSUFFICIENT"
    assert "0/3" in identity.describe(result)


def test_all_two_window_patterns_and_order_independence():
    changes = Counter()
    expected = {
        (MODEL, MODEL): "STABLE",
        (MODEL, "other"): "NEW_SIGNAL",
        ("other", "other"): "PERSISTENT_SIGNAL",
        ("other", MODEL): "RECOVERY",
    }
    for leaders in product((MODEL, "other"), repeat=6):
        runs = [paired_run(n, leader) for n, leader in enumerate(leaders)]
        result = identity.summarize(runs[3:], before=runs[:3])
        assert result == identity.summarize(runs[3:][::-1], before=runs[:3][::-1])
        assert result["before"]["paired_top1"] == result["paired_top1"] == 3
        assert result["before"]["last_at"] == "2025-02-01T10:00:02+00:00"
        assert result["first_at"] == "2025-02-01T10:00:03+00:00"
        changes[result["change"]] += 1
        if len(set(leaders[:3])) == len(set(leaders[3:])) == 1:
            assert result["change"] == expected[leaders[0], leaders[3]]
    assert changes == Counter(STABLE=1, NEW_SIGNAL=1, PERSISTENT_SIGNAL=1, RECOVERY=1, AMBIGUOUS=60)


def test_conflicting_controls_and_alternatives_cannot_confirm_a_change():
    before = [paired_run(n, "third") for n in range(3)]
    current = [paired_run(n, "other") for n in range(3, 6)]
    assert identity.summarize(current, before=before)["change"] == "AMBIGUOUS"
    before = [paired_run(n) for n in range(3)]
    current[-1]["scores"][0] = score("reference", "other")
    result = identity.summarize(current, before=before)
    assert result["paired"] == 3 and result["paired_top1"] == 2
    assert result["change"] == "AMBIGUOUS"


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("gap", ["short", "missing", "extra_unscored", "no_auth", "no_digest"])
def test_strict_changes_require_complete_pairs_and_settings(side, gap):
    before = [paired_run(n) for n in range(3)]
    current = [paired_run(n, "other") for n in range(4, 7)]
    target = (before, current)[side]
    if gap == "short":
        target.pop()
    elif gap == "missing":
        target[1]["scores"][0] = score("reference", None)
    elif gap == "extra_unscored":
        target.append(paired_run(3 if side == 0 else 7, None))
    else:
        for doc in before + current:
            del doc["plan"]["fingerprint"]["auth_mode" if gap == "no_auth" else "bank_sha256"]
    assert identity.summarize(current, before=before)["change"] == "INSUFFICIENT"


@pytest.mark.parametrize("issue", ["overlap", "equal", "id", "route", "auth", "bank", "empty"])
def test_cross_window_checks_apply_even_when_each_set_is_valid(issue):
    before = [paired_run(n) for n in range(3)]
    current = [paired_run(n, "other") for n in range(3, 6)]
    if issue in ("overlap", "equal"):
        before[2]["run"]["at"] = "2025-02-01T13:00:0" + ("4" if issue == "overlap" else "3") + "+03:00"
    if issue == "id":
        before[1]["run"]["id"] = current[2]["run"]["id"]
    if issue == "empty":
        before = []
    for doc in before:
        if issue == "route":
            doc["run"]["route_hash"] = "a" * 64
        if issue == "auth":
            doc["plan"]["fingerprint"]["auth_mode"] = "bearer"
        if issue == "bank":
            doc["plan"]["fingerprint"]["bank_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        identity.summarize(current, before=before)


def test_dates_and_history_do_not_export_identifiers_or_raw_fields():
    early = [paired_run(n) for n in range(3)]
    early[0]["run"]["at"] = "2025-02-01T13:00:00+03:00"
    early[0]["note"] = "private"
    result = identity.summarize([paired_run(n, "other") for n in range(3, 6)], before=early)
    assert result["before"]["first_at"] == "2025-02-01T10:00:00+00:00"
    text = identity.describe(result)
    assert "NEW_SIGNAL" in text and "Ранее" in text and "other" in text
    for value in ("private", "b" * 64, "e" * 64, early[0]["run"]["id"]):
        assert value not in text and value not in json.dumps(result)


def absent(n):
    doc = combined(n)
    fp = doc["plan"]["fingerprint"]
    fp.update(available=False, max_calls=0)
    del fp["model"], doc["scores"], doc["fingerprint_skipped"]
    doc["plan"]["max_calls"] = doc["calls"] = 2
    return doc


def test_missing_bank_model_is_visible_without_an_identity_signal():
    result = identity.summarize([absent(n) for n in range(3)])
    assert result["verdict"] == "NO_REFERENCE"
    assert result["no_reference"] == result["runs"] == 3
    assert not (result["scored"] or result["controls"] or result["skipped"] or result["unscored"])
    assert "нет эталона" in identity.describe(result)
    assert identity.summarize([absent(3)], before=[absent(2)])["change"] == "INSUFFICIENT"
    with pytest.raises(ValueError):
        identity.summarize([absent(0), combined(1)])


@pytest.mark.parametrize("issue", ["scored", "skipped", "calls", "budget", "model", "api_only", "rows"])
def test_missing_bank_is_not_an_escape_from_report_validation(issue):
    doc = absent(1)
    if issue == "scored":
        doc["scores"] = [score("lab", "other")]
    elif issue == "skipped":
        doc["fingerprint_skipped"] = ["lab"]
    elif issue == "calls":
        doc["calls"] = 3
    elif issue == "budget":
        doc["plan"]["fingerprint"]["max_calls"] = 3
    elif issue == "model":
        doc["plan"]["fingerprint"]["model"] = MODEL
    elif issue == "api_only":
        doc["plan"]["scenarios"] = {}
        doc["plan"]["max_calls"] = doc["calls"] = 0
        doc.update(limits={}, rows=[])
    else:
        doc["rows"][0]["http"] = [429]
    with pytest.raises(ValueError):
        identity.summarize([doc])


@pytest.mark.parametrize("fields", [{"rank": 2}, {"top3": [{"model": "other"}]}, {"http": 403}])
def test_unscored_results_cannot_claim_a_conflicting_rank_or_http(fields):
    doc = report(1, None)
    doc["scores"][0].update(fields)
    with pytest.raises(ValueError):
        identity.summarize([doc])


def test_identity_cli_windows_share_file_limit(tmp_path, capsys, monkeypatch):
    from kya import __main__ as cli

    paths = []
    for n in range(6):
        path = tmp_path / f"series-{n}.json"
        path.write_text(json.dumps(paired_run(n, MODEL if n < 3 else "other")), encoding="utf-8")
        paths.append(str(path))
    args = ["identity", "--before", paths[0], "--before", *paths[1:3], "--report", *paths[3:]]
    assert cli.main([*args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["change"] == "NEW_SIGNAL" and data["before"]["verdict"] == "CONSISTENT"
    assert cli.main(args) == 0
    assert "NEW_SIGNAL" in capsys.readouterr().out
    assert cli.main(["identity", "--report", *paths[:3], "--before", *paths[3:]]) == 2
    monkeypatch.setattr(cli, "load", lambda path: pytest.fail("file limit must precede reading"))
    assert cli.main([*args, "--before", *([paths[0]] * 95)]) == 2
