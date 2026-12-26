"""Unit tests for Stage 1 Layer 6 unified 7-direction traffic-light verdict module."""

import pytest

from kya import verdict


def test_rule2_gemini_working_pair_is_ok_with_5_of_7_coverage():
    res = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}, {"scenario": "tool.json", "status": "PASS"}],
        quality={"status": "STABLE", "correct": 8, "graded": 8},
        identity={"verdict": "CONSISTENT", "scored": 3, "runs": 3},
        uptime={"state": "healthy", "availability_pct": 100.0},
        latency={"state": "healthy", "sample_count": 20},
        cache={"read_known": 0},  # Gemini has no cache read counter
        tokens={"usage_status": "ok", "has_tokenizer": False},  # No local tokenizer for Gemini
    )
    assert res["overall"] == verdict.OK
    assert res["coverage"] == {"checked": 5, "total": 7}
    assert res["dimensions"]["cache"]["status"] == verdict.INCONCLUSIVE
    assert res["dimensions"]["cache"]["reason"] == "no_cache_counter"
    assert res["dimensions"]["tokens"]["status"] == verdict.INCONCLUSIVE
    assert res["dimensions"]["tokens"]["reason"] == "no_tokenizer"


def test_rule2_uptime_ping_alone_without_api_stays_inconclusive():
    res = verdict.evaluate(uptime={"state": "healthy"})
    assert res["overall"] == verdict.INCONCLUSIVE
    assert res["coverage"] == {"checked": 1, "total": 7}


def test_critical_in_any_direction_overrides_everything():
    # Confirmed token excess -> CRITICAL even if API/Quality/Identity are OK
    res = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        quality={"status": "STABLE", "correct": 8, "graded": 8},
        identity={"verdict": "CONSISTENT", "scored": 3, "runs": 3},
        tokens={"usage_status": "ok", "input_signal": "suspected_excess", "output_signal": "no_excess"},
    )
    assert res["overall"] == verdict.CRITICAL
    assert "tokens:suspected_excess" in res["reasons"]

    # Suspected substitution via trust -> CRITICAL
    res2 = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        trust={"status": "SUSPECTED_SUBSTITUTION", "fresh": True, "hosting_conflict": False, "fingerprint": {"alternatives": {"other": 3}, "scored": 3, "runs": 3}},
    )
    assert res2["overall"] == verdict.CRITICAL
    assert res2["dimensions"]["identity"]["status"] == verdict.CRITICAL


def test_warnings_never_escalate_to_critical():
    res = verdict.evaluate(
        api_rows=[{"scenario": "text.sse", "status": "PASS", "reasoning_encrypted_mismatch": True}],
        quality={"status": "STABLE", "correct": 8, "graded": 8, "format_warnings": {"beads": "format_warning"}},
        identity={"verdict": "SINGLE_SIGNAL", "alternatives": {"gpt-5.6-terra": 1}, "scored": 1, "runs": 1},
        cache={"status": "no_reuse"},
        tokens={"usage_status": "ok", "usage_warning": "mirror_zero_usage"},
        latency={"state": "slow_ttft", "sample_count": 20},
    )
    assert res["overall"] == verdict.WARNING
    for name in ("api", "quality", "identity", "cache", "tokens", "latency"):
        assert res["dimensions"][name]["status"] == verdict.WARNING


def test_stale_or_hosting_conflict_forces_inconclusive_unless_critical():
    res_stale = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        fresh=False,
    )
    assert res_stale["overall"] == verdict.INCONCLUSIVE and res_stale["reasons"] == ["stale"]

    res_conflict = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        hosting_conflict=True,
    )
    assert res_conflict["overall"] == verdict.INCONCLUSIVE and res_conflict["reasons"] == ["hosting_conflict"]


def test_low_latency_samples_and_unscored_dubias_give_clear_inconclusive_reasons():
    res = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        latency={"state": "healthy", "sample_count": 3},
        identity={"decision": "partial", "unscored_reason": "truncated_max_tokens", "scored": 0, "runs": 1},
    )
    assert res["overall"] == verdict.OK
    assert res["dimensions"]["latency"]["status"] == verdict.INCONCLUSIVE
    assert res["dimensions"]["latency"]["reason"] == "low_samples"
    assert res["dimensions"]["identity"]["status"] == verdict.INCONCLUSIVE
    assert res["dimensions"]["identity"]["reason"] == "truncated_max_tokens"


def test_latency_sla_breach_becomes_critical():
    res = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        latency={"state": "slow_total", "sample_count": 20, "sla_breach": True},
    )
    assert res["overall"] == verdict.CRITICAL
    assert res["dimensions"]["latency"]["reason"] == "sla_breach"


def test_missing_reasoning_evidence_does_not_turn_working_api_grey():
    res = verdict.evaluate(
        api_rows=[
            {"scenario": "text.json", "status": "PASS"},
            {"scenario": "tool.json", "status": "PASS"},
            {"scenario": "reasoning.json", "status": "INCONCLUSIVE", "reason": "missing_reasoning_evidence"},
        ],
    )
    assert res["dimensions"]["api"]["status"] == verdict.OK
    assert res["dimensions"]["api"]["details"]["unconfirmed_reasoning"] == ["reasoning.json"]
    assert res["overall"] == verdict.OK
    assert res["coverage"] == {"checked": 1, "total": 7}


def test_missing_reasoning_evidence_preserves_warnings_and_stays_inconclusive_alone_or_with_network_error():
    warn = verdict.evaluate(
        api_rows=[
            {"scenario": "text.sse", "status": "PASS", "reasoning_encrypted_mismatch": True},
            {"scenario": "reasoning.json", "status": "INCONCLUSIVE", "reason": "missing_reasoning_evidence"},
        ],
    )
    assert warn["dimensions"]["api"]["status"] == verdict.WARNING
    assert warn["dimensions"]["api"]["details"]["unconfirmed_reasoning"] == ["reasoning.json"]
    assert warn["overall"] == verdict.WARNING

    alone = verdict.evaluate(
        api_rows=[
            {"scenario": "reasoning.json", "status": "INCONCLUSIVE", "reason": "missing_reasoning_evidence"},
        ],
    )
    assert alone["dimensions"]["api"]["status"] == verdict.INCONCLUSIVE
    assert alone["dimensions"]["api"]["reason"] == "missing_reasoning_evidence"
    assert alone["overall"] == verdict.INCONCLUSIVE

    with_net_err = verdict.evaluate(
        api_rows=[
            {"scenario": "text.json", "status": "PASS"},
            {"scenario": "reasoning.json", "status": "INCONCLUSIVE", "reason": "missing_reasoning_evidence"},
            {"scenario": "tool.json", "status": "INCONCLUSIVE", "reason": "http_unavailable"},
        ],
    )
    assert with_net_err["dimensions"]["api"]["status"] == verdict.INCONCLUSIVE
    assert with_net_err["dimensions"]["api"]["reason"] == "http_unavailable"
    assert with_net_err["overall"] == verdict.INCONCLUSIVE


@pytest.mark.parametrize(
    "status,reason",
    [
        ("FAIL", "expected_rejection"),
        ("FAIL", "invalid_error"),
        ("INCONCLUSIVE", "unrelated_rejection"),
    ],
)
def test_reject_limit_maps_to_warning_not_critical_or_grey(status, reason):
    res = verdict.evaluate(
        api_rows=[
            {"scenario": "text.json", "status": "PASS"},
            {"scenario": "tool.json", "status": "PASS"},
            {"scenario": "reject_limit.json", "status": status, "reason": reason},
        ],
    )
    assert res["dimensions"]["api"]["status"] == verdict.WARNING
    assert res["dimensions"]["api"]["reason"] == f"reject_limit:{reason}"
    assert res["overall"] == verdict.WARNING

    # Real failure on another scenario still produces CRITICAL
    real_fail = verdict.evaluate(
        api_rows=[
            {"scenario": "text.json", "status": "PASS"},
            {"scenario": "tool.json", "status": "FAIL", "reason": "invalid_arguments"},
            {"scenario": "reject_limit.json", "status": status, "reason": reason},
        ],
    )
    assert real_fail["dimensions"]["api"]["status"] == verdict.CRITICAL
    assert real_fail["overall"] == verdict.CRITICAL
