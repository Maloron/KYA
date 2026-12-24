"""Synthetic Dubias results. Redirects do not change raw rankings or bank keys."""

import pytest
from test_bank import group

from kya import bank, identity, trust

OLD = "gemini-3.7-flash"
NEW = "gemini-3.8-flash"


@pytest.mark.parametrize(
    "old,new",
    [
        (OLD, NEW),
        ("gemini-2.5-pro", NEW),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
        ("gemini-3.5-flash", "gemini-3.6-flash"),
    ],
)
def test_only_direct_google_redirects(old, new):
    pair = {"from": old, "to": new}
    assert identity.possible_redirect(old, new, "google") == pair
    assert identity.possible_redirect(new, old) == pair
    assert identity.possible_redirect(old, old) == pair
    assert identity.possible_redirect(new, new) is None
    assert identity.possible_redirect(new, old, "vertex") is None
    assert identity.possible_redirect(old, None) is None


@pytest.mark.parametrize("model,leader", [(OLD, NEW), (NEW, OLD), (OLD, OLD)])
def test_redirect_preserves_old_controls_and_observations(model, leader):
    opts = {"api": "gemini", "model": model, "api_tests": False}
    control = group(1, tag="control", platform="google", top=model, **opts)
    for doc in control:
        doc["run"]["contract"] = "kya.checks/1"
    data = bank.build(reports=control, gateway_control=True)
    reports = group(10, top=leader, **opts)
    result = identity.summarize(reports)
    assert result["verdict"] == "AMBIGUOUS"
    assert result["top1"] == (3 if model == leader else 0)
    assert result["possible_redirect"] == {"from": OLD, "to": NEW}
    assert "Gemini Developer API" in identity.describe(result)
    compared = bank.compare(data, reports)
    assert compared["leaders"] == {leader: 3}
    assert compared["results"][0]["reference_leaders"] == {model: 3}
    assert compared["results"][0]["fingerprint"] == "AMBIGUOUS"
    assert compared["status"] == "REVIEW" and not compared["matches"]
    assert "Gemini Developer API" in bank.describe(compared)
    assert (
        bank.compare(data, group(20, model=NEW if model == OLD else OLD, api="gemini"))["status"]
        == "NO_REFERENCE"
    )


def test_vertex_does_not_inherit_google_redirect():
    opts = {"api": "gemini", "model": OLD, "top": OLD, "api_tests": False}
    controls = group(1, tag="google", platform="google", **opts)
    controls += group(4, tag="vertex", platform="vertex", **opts)
    data = bank.build(reports=controls, gateway_control=True)
    reports = group(10, platform="vertex", **opts)
    assert identity.summarize(reports)["verdict"] == "CONSISTENT"
    comparison = bank.compare(data, reports)
    assert comparison["matches"] == ["vertex"]
    assert "Эталон google" in bank.describe(comparison)
    assert "possible_redirect" not in comparison


def test_mixed_leaders_keep_the_explanation_but_not_for_unrelated_alternatives():
    data = bank.build(reports=group(1, tag=None, api="gemini", model=NEW, top=NEW))
    docs = group(10, api="gemini", model=NEW, top=NEW)
    for doc in docs:
        doc["plan"]["fingerprint"]["auth_mode"] = "native"
    docs[1] = group(10, api="gemini", model=NEW, top=OLD)[1]
    docs[1]["plan"]["fingerprint"]["auth_mode"] = "native"
    result = trust.assess(data, docs)
    assert result["fingerprint"]["verdict"] == "AMBIGUOUS"
    assert result["fingerprint"]["possible_redirect"] == {"from": OLD, "to": NEW}
    assert "Gemini Developer API" in trust.describe(result)
    docs[2] = group(10, api="gemini", model=NEW, top="gemini-3.6-flash")[2]
    docs[2]["plan"]["fingerprint"]["auth_mode"] = "native"
    assert "possible_redirect" not in trust.assess(data, docs)["fingerprint"]


def test_no_equivalence_via_common_successor_or_similar_name():
    assert identity.possible_redirect(OLD, "gemini-2.5-pro") is None
    assert identity.possible_redirect(NEW, OLD + "-preview") is None
    for leader, verdict in [(NEW, "CONSISTENT"), ("gemini-3.6-flash", "REPEATED_SIGNAL")]:
        assert identity.summarize(group(1, api="gemini", model=NEW, top=leader))["verdict"] == verdict


def test_unrelated_api_failure_does_not_turn_redirect_into_substitution():
    data = bank.build(reports=group(1, tag=None, api="gemini", model=NEW, top=NEW))
    reports = group(10, api="gemini", model=NEW, top=OLD)
    for doc in reports:
        doc["plan"]["fingerprint"]["auth_mode"] = "native"
        doc["rows"][0].update(status="FAIL", reason="wrong_receipt")
    assert trust.assess(data, reports)["status"] == "API_DIFF"
    for doc in reports:
        doc["scores"][0]["top3"][0]["model"] = "gemini-3.6-flash"
    assert trust.assess(data, reports)["status"] == "SUSPECTED_SUBSTITUTION"
