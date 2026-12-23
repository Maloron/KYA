"""Synthetic saved reports only. Every comparison must work with the network disabled."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from kya import bank, baseline


def report(i, *, api="chat", model="model-a", platform=None, tag="unknown", api_tests=True, top=None):
    side = "candidate" if tag else "reference"
    run = {
        "format": baseline.LIVE,
        "contract": baseline.CONTRACT,
        "id": f"{i:032x}",
        "at": (datetime.now(timezone.utc) - timedelta(minutes=i)).isoformat(),
    }
    if tag:
        run.update(route_tag=tag, route_hash="a" * 64 if tag == "unknown" else "b" * 64)
    if platform:
        run.update(platform=platform)
    plan = {"targets": [side], "scenarios": {}, "max_calls": 0}
    doc = {
        "model": model,
        "api": api,
        "run": run,
        "sent": True,
        "plan": plan,
        "limits": {},
        "reference": None,
        "rows": [],
    }
    if api_tests:
        plan.update(max_calls=1, scenarios={"text.json": 1})
        doc["limits"]["text.json"] = 128
        doc["rows"].append(
            {
                "api": api,
                "model": model,
                "target": side,
                "scenario": "text.json",
                "calls": 1,
                "http": [200],
                "status": "PASS",
                "reason": None,
            }
        )
    if top:
        plan["fingerprint"] = {
            "available": True,
            "bank": "2020-01-01T00:00:00Z",
            "bank_sha256": "e" * 64,
            "model": model,
            "max_calls": 3,
            "max_tokens": 128,
        }
        if tag:
            plan["fingerprint"]["auth_mode"] = "bearer"
        plan["max_calls"] += 3
        doc["fingerprint_skipped"] = []
        doc["scores"] = [
            {
                "tag": tag or "reference",
                "model": model,
                "decision": "scored",
                "used": 3,
                "rank": 1 if top == model else 2,
                "top3": [{"model": top}],
                "statuses": [200] * 3,
            }
        ]
    doc["calls"] = plan["max_calls"]
    return doc


def group(n, **kw):
    return [report(i, **kw) for i in range(n, n + 3)]


def routes(result):
    return {entry["platform"]: entry["status"] for entry in result["results"]}


def two_platforms(**kw):
    data = bank.build(reports=group(1, tag=None, **kw))
    return bank.build(
        reports=group(4, tag="cloud", platform="azure", **kw),
        gateway_control=True,
        extend=data,
        upstream_api="responses",
    )


def test_exact_api_model_and_platform_no_winner_on_a_tie():
    data = two_platforms()
    extra = group(8, tag=None, api="responses") + group(11, tag=None, model="model-a-2025")
    data = bank.build(reports=extra, extend=data)
    result = bank.compare(data, [report(20)])
    assert len(bank.inventory(data)["entries"]) == 4
    assert routes(result) == {"openai": "MATCH", "azure": "MATCH"}
    assert result["status"] == "MULTIPLE_MATCHES" and result["platform"] == "unknown"
    assert result["matches"] == ["azure", "openai"]
    assert {r["platform"]: r["upstream_api"] for r in result["results"]} == {
        "azure": "responses",
        "openai": "chat",
    }
    assert routes(bank.compare(data, [report(22, api="responses")])) == {"openai": "MATCH"}
    assert bank.compare(data, [report(20, model="model-a-2026")])["status"] == "NO_REFERENCE"
    assert bank.compare(data, [report(20, api="messages")])["results"] == []
    assert "route_hash" not in repr(result) and "route_tag" not in repr(result)
    assert "azure" in bank.describe(result)


@pytest.mark.parametrize(
    "api,provider", [("messages", "anthropic"), ("gemini", "google"), ("responses", "openai")]
)
def test_official_controls_and_legacy_import(api, provider):
    docs = group(1, tag=None, api=api)
    data = bank.build(baselines=[baseline.build(docs)])
    assert data == bank.build(reports=docs)
    assert bank.inventory(data)["entries"][0]["platform"] == provider
    with pytest.raises(ValueError):
        bank.build(baselines=[baseline.build(docs)], platform="azure")


def test_import_gateway_with_explicit_confirmation_only():
    docs = group(5, tag="gw")
    ref = baseline.build(docs, gateway_control=True)
    with pytest.raises(ValueError):
        bank.build(baselines=[ref])
    data = bank.build(baselines=[ref], platform="azure")
    assert data == bank.build(reports=docs, gateway_control=True, platform="azure")
    assert "platform" not in ref and data["entries"][0]["source"] == "gateway"
    for r in docs:
        r["run"]["platform"] = "openai"
    with pytest.raises(ValueError):
        bank.build(reports=docs, gateway_control=True, platform="azure")


def test_bedrock_requires_an_explicit_gateway_control():
    docs = group(1, api="messages", tag="cloud")
    docs[0]["hosting"] = {
        "candidate": {
            "api": {"http_200": 1, "signals": {"bedrock.message_id": 1}, "hint": "bedrock_possible"},
            "fingerprint": {"http_200": 0, "signals": {}, "hint": "unknown"},
        }
    }
    with pytest.raises(ValueError):
        bank.build(reports=docs, gateway_control=True)
    with pytest.raises(ValueError):
        bank.build(reports=docs, gateway_control=True, platform="anthropic")
    with pytest.raises(ValueError):
        bank.build(reports=group(4, api="messages", tag=None), platform="bedrock")
    data = bank.build(reports=docs, gateway_control=True, platform="bedrock")
    for doc in docs:
        doc["run"]["platform"] = "bedrock"
    assert bank.build(reports=docs, gateway_control=True) == data
    assert bank.build(baselines=[baseline.build(docs, gateway_control=True)]) == data
    assert data["entries"][0]["source"] == "gateway"
    with pytest.raises(ValueError):
        bank.build(reports=docs, gateway_control=True, platform="anthropic")


def test_bedrock_fingerprint_is_bound_to_release_and_bank():
    options = {"api": "messages", "platform": "bedrock", "api_tests": False, "top": "model-a"}
    docs = group(1, tag="cloud", **options)
    with pytest.raises(ValueError):
        bank.build(reports=docs[:2], gateway_control=True)
    data = bank.build(reports=docs, gateway_control=True)
    probes = group(8, **options)
    assert bank.compare(data, probes)["matches"] == ["bedrock"]
    assert bank.compare(data, [report(20, api="messages", model="model-a-v2")])["status"] == "NO_REFERENCE"
    for doc in probes:
        doc["plan"]["fingerprint"]["bank_sha256"] = "f" * 64
    result = bank.compare(data, probes)
    assert not result["matches"] and result["results"][0]["fingerprint"] == "NOT_COMPARABLE"


def test_update_replaces_only_requested_group():
    data = two_platforms()
    original = deepcopy(data)
    updated = group(8, tag=None)
    with pytest.raises(ValueError):
        bank.build(reports=updated, extend=data)
    new = bank.build(reports=updated, extend=data, replace=True)
    assert data == original and new != data
    assert new["entries"][0] == data["entries"][0] and new["entries"][1] != data["entries"][1]
    with pytest.raises(ValueError):
        bank.build(reports=updated + updated)
    updated[1]["run"]["at"] = updated[0]["run"]["at"]
    with pytest.raises(ValueError):
        bank.build(reports=updated)


def test_route_checks_are_per_control():
    data = two_platforms()
    candidate = report(7)
    candidate["run"]["route_hash"] = "b" * 64
    assert routes(bank.compare(data, [candidate])) == {"azure": "VERIFY_ROUTES", "openai": "MATCH"}
    assert routes(bank.compare(data, [candidate], routes_verified=True))["azure"] == "MATCH"
    candidate["run"]["route_tag"] = "cloud"
    assert routes(bank.compare(data, [candidate], routes_verified=True))["azure"] == "SAME_ROUTE"
    with pytest.raises(ValueError):
        bank.compare(data, [report(4)], routes_verified=True)
    with pytest.raises(ValueError):
        bank.compare(data, [report(8), report(9, tag="other")])
    with pytest.raises(ValueError):
        bank.compare(data, [report(8), report(8)])


def test_stale_and_wrong_limit_do_not_win():
    data = two_platforms()
    data["entries"][0]["runs"][0]["at"] = "2020-01-01T00:00:00Z"
    assert routes(bank.compare(data, [report(12)])) == {"openai": "MATCH", "azure": "STALE"}
    candidate = report(12)
    candidate["limits"]["text.json"] = 64
    result = bank.compare(data, [candidate])
    assert result["status"] == "NO_COMPARABLE" and not result["matches"]
    assert result["results"][1]["counts"] == {"NOT_COMPARABLE": 1}
    with pytest.raises(ValueError):
        bank.compare(data, [candidate, report(13)])


def test_difference_and_missing_evidence_are_distinct():
    docs = group(1, tag=None)
    docs[0]["rows"][0].update(status="FAIL", reason="wrong_text")
    data = bank.build(reports=docs)
    candidate = report(12)
    candidate["rows"][0].update(status="FAIL", reason="wrong_text")
    assert bank.compare(data, [candidate])["results"][0]["counts"] == {"NO_EVIDENCE": 1}
    assert routes(bank.compare(two_platforms(), [candidate])) == {"azure": "DIFF", "openai": "DIFF"}
    candidate["rows"][0].update(status="INCONCLUSIVE", http=[429])
    assert bank.compare(two_platforms(), [candidate])["status"] == "NO_COMPARABLE"


@pytest.mark.parametrize("bad", ["counts", "unknown", "platform", "repeat", "raw", "extra", "cap", "mode"])
def test_corrupt_bank_is_not_trusted(bad):
    data = two_platforms()
    row = data["entries"][0]
    test = row["scenarios"]["text.json"]
    if bad == "counts":
        test["counts"]["PASS"] = 2
    if bad == "unknown":
        row["model"] = "https://invalid.example/path"
    if bad == "platform":
        row["platform"] = "unknown"
    if bad == "repeat":
        data["entries"][1]["runs"] = row["runs"]
    if bad == "raw":
        row["private"] = "do-not-copy"
    if bad == "extra":
        test["settings"]["private"] = 42
    if bad == "cap":
        test["settings"]["limit"] = True
    if bad == "mode":
        test["settings"]["mode"] = "adaptive"
    with pytest.raises(ValueError):
        bank.compare(data, [report(12)])


@pytest.mark.parametrize("api_tests", [True, False])
def test_separate_dubias_leaders_and_reference_bank_version(api_tests):
    kw = {"top": "model-a", "api_tests": api_tests}
    data = two_platforms(**kw)
    probes = group(10, **kw)
    result = bank.compare(data, probes)
    assert result["status"] == "MULTIPLE_MATCHES"
    assert all(r["fingerprint"] == "MATCH" for r in result["results"])
    assert all(r["reference_leaders"] == {"model-a": 3} for r in result["results"])
    assert bank.describe(result).count("model-a (3/3)") == 3
    assert "bank_sha256" not in repr(result)
    assert bank.compare(data, probes[:1])["results"][0]["fingerprint"] == "INSUFFICIENT"
    for r in probes:
        r["plan"]["fingerprint"]["bank_sha256"] = "f" * 64
    assert bank.compare(data, probes)["results"][0]["fingerprint"] == "NOT_COMPARABLE"
    other = group(13, api_tests=api_tests, top="other")
    diff = bank.compare(data, other)
    assert diff["status"] == "REVIEW" and diff["platform"] == "unknown"
    assert diff["results"][0]["fingerprint"] == "DIFFERENT_LEADER"
    assert bank.compare(data, [other[0], *group(17, **kw)])["results"][0]["fingerprint"] == "AMBIGUOUS"


def test_compared_live_reference_never_inherits_candidate_platform():
    docs = group(10, tag=None, api="messages", top="model-a", api_tests=False)
    for d in docs:
        d["run"].update(route_tag="cloud", route_hash="a" * 64, platform="azure")
        d["plan"]["targets"].append("candidate")
        d["plan"].update(max_calls=6)
        d["plan"]["fingerprint"].update(auth_mode="bearer", max_calls=6)
        d["scores"].append(dict(d["scores"][0], tag="cloud", rank=2, top3=[{"model": "other"}]))
        d["calls"] = 6
    direct = bank.build(reports=docs)["entries"][0]
    assert direct["fingerprint"]["auth_mode"] == "native" and direct["platform"] == "anthropic"
    assert direct["fingerprint"]["leaders"] == {"model-a": 3}
    gateway = bank.build(reports=docs, gateway_control=True)["entries"][0]
    assert gateway["fingerprint"]["auth_mode"] == "bearer" and gateway["platform"] == "azure"
    assert gateway["fingerprint"]["leaders"] == {"other": 3}


def test_missing_or_unusable_dubias_can_never_be_a_full_match():
    data = two_platforms(top="model-a")
    for docs in ([report(10)], [report(10, top="other")], group(10, api_tests=False, top="model-a")):
        result = bank.compare(data, docs)
        assert result["status"] == "PARTIAL" and not result["matches"]
    assert result["results"][0]["counts"] == {"NOT_TESTED": 3}
    probes = group(12, top="model-a")
    for d in probes:
        d["plan"]["fingerprint"]["bank_sha256"] = "b" * 64
    result = bank.compare(data, probes)
    assert result["status"] == "PARTIAL" and not result["matches"]
    for d in probes:
        del d["plan"]["fingerprint"]["bank_sha256"]
    assert bank.compare(data, probes)["status"] == "PARTIAL"
    with pytest.raises(ValueError):
        bank.build(reports=probes, gateway_control=True, platform="azure")
    assert bank.compare(two_platforms(), group(22, top="model-a"))["status"] == "PARTIAL"


def test_an_api_only_control_does_not_hide_a_different_leader():
    data = bank.build(reports=group(1, tag=None))
    data = bank.build(
        reports=group(5, tag="cloud", platform="azure", top="model-a"), gateway_control=True, extend=data
    )
    result = bank.compare(data, group(10, top="other"))
    assert result["status"] == "REVIEW" and not result["matches"]
    assert routes(result) == {"azure": "REVIEW", "openai": "PARTIAL"}


@pytest.mark.parametrize("rate_limited", [True, False])
def test_paired_dubias_controls_are_not_discarded(rate_limited):
    kwargs = {"top": "model-a", "api_tests": False}
    data = bank.build(reports=group(1, tag=None, **kwargs))
    probes = group(5, **kwargs)
    for d in probes:
        d["plan"]["targets"] = ["reference", "candidate"]
        d["plan"]["max_calls"] = d["plan"]["fingerprint"]["max_calls"] = 6
        d["reference"] = "reference"
        ref = dict(d["scores"][0], tag="reference", rank=2, top3=[{"model": "other"}])
        if rate_limited:
            ref = {
                "tag": "reference",
                "model": "model-a",
                "decision": "partial",
                "used": 0,
                "statuses": [429],
                "http": 429,
            }
        d["scores"].insert(0, ref)
        d["calls"] = 3 + len(ref["statuses"])
    result = bank.compare(data, probes)
    assert not result["matches"]
    assert result["results"][0]["fingerprint"] == ("INSUFFICIENT" if rate_limited else "AMBIGUOUS")
    with pytest.raises(ValueError):
        bank.build(reports=probes, gateway_control=True, platform="azure")


def test_mixed_hosting_signals_require_review_and_cannot_seed_a_control():
    data = two_platforms(top="model-a")
    probes = group(10, top="model-a", platform="openai")
    for d in probes:
        d["hosting"] = {
            "candidate": {
                "api": {"http_200": 1, "signals": {}, "hint": "unknown"},
                "fingerprint": {"http_200": 3, "signals": {"azure.filter": 1}, "hint": "azure_possible"},
            }
        }
    result = bank.compare(data, probes)
    assert result["status"] == "REVIEW" and result["hosting_conflict"]
    assert all(r["fingerprint"] == "AMBIGUOUS" for r in result["results"])
    for d in probes:
        del d["run"]["platform"]
    with pytest.raises(ValueError):
        bank.build(reports=probes, gateway_control=True, platform="openai")
    assert bank.compare(data, probes)["hosting_hint"] == "azure_possible"


def test_same_release_leader_is_ambiguous():
    model = "claude-sonnet-4-6"
    docs = group(1, model=model, api="messages", tag=None, top="claude-sonnet-4.6")
    probes = group(8, model=model, api="messages", top=model)
    for d in docs + probes:
        d["plan"]["fingerprint"]["model"] = d["scores"][0]["model"] = "claude-sonnet-4.6"
    for d in docs:
        d["scores"][0]["rank"] = 1
    for d in probes:
        d["plan"]["fingerprint"]["auth_mode"] = "native"
        d["scores"][0]["rank"] = 2
    result = bank.compare(bank.build(reports=docs), probes)
    assert result["results"][0]["fingerprint"] == "AMBIGUOUS"


def test_no_relabelling_one_route_or_reference_only_reports():
    with pytest.raises(ValueError):
        bank.build(
            reports=group(1, tag="a", platform="openai") + group(5, tag="a", platform="azure"),
            gateway_control=True,
        )
    with pytest.raises(ValueError):
        bank.build(reports=group(8, tag=None, platform="bedrock"))
    docs = group(4, tag=None, top="model-a")
    docs[0]["plan"]["fingerprint"]["auth_mode"] = "bearer"
    with pytest.raises(ValueError):
        bank.build(reports=docs)
    candidate = report(10, top="model-a")
    del candidate["run"]["route_tag"]
    with pytest.raises(ValueError, match="route-tag"):
        bank.compare(two_platforms(), [candidate])


def test_disallow_official_litellm_setting_in_imported_reference():
    ref = baseline.build(group(1, tag=None))
    test = ref["scenarios"].pop("text.json")
    test["settings"]["profile"] = "litellm"
    ref["scenarios"]["text.sse"] = test
    with pytest.raises(ValueError):
        bank.build(baselines=[ref])


@pytest.mark.parametrize("gateway", [False, True])
def test_legacy_baseline_cannot_erase_an_undeclared_azure_hint(gateway):
    docs = group(1, tag="cloud" if gateway else None)
    side = "candidate" if gateway else "reference"
    docs[0]["hosting"] = {
        side: {
            "api": {"http_200": 1, "signals": {"azure.headers": 1}, "hint": "azure_possible"},
            "fingerprint": {"http_200": 0, "signals": {}, "hint": "unknown"},
        }
    }
    with pytest.raises(ValueError):
        baseline.build(docs, gateway_control=gateway)
    with pytest.raises(ValueError):
        bank.build(reports=docs, gateway_control=gateway, platform="openai")
    if gateway:
        azure = bank.build(reports=docs, gateway_control=True, platform="azure")
        assert azure["entries"][0]["platform"] == "azure"


def test_api_can_seed_when_dubias_has_no_such_model():
    docs = group(1, tag=None, top="model-a")
    for doc in docs:
        fp = doc["plan"]["fingerprint"]
        fp.update(available=False, max_calls=0)
        del fp["model"], doc["scores"], doc["fingerprint_skipped"]
        doc["plan"]["max_calls"] = doc["calls"] = 1
    data = bank.build(reports=docs)
    assert "fingerprint" not in data["entries"][0]
    assert bank.compare(data, [report(9)])["status"] == "MATCH"


@pytest.mark.parametrize("field,value", [("auth_mode", "bearer"), ("max_tokens", 64)])
def test_import_rejects_inconsistent_dubias_settings(field, value):
    data = bank.build(reports=group(1, api="messages", tag=None, top="model-a"))
    data["entries"][0]["fingerprint"][field] = value
    with pytest.raises(ValueError):
        bank.inventory(data)
