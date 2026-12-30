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
        quality={"status": "WATCH", "correct": 7, "graded": 8, "missed_stable": ["beads"]},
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
def test_reject_limit_maps_to_info_note_and_keeps_ok(status, reason):
    res = verdict.evaluate(
        api_rows=[
            {"scenario": "text.json", "status": "PASS"},
            {"scenario": "tool.json", "status": "PASS"},
            {"scenario": "reject_limit.json", "status": status, "reason": reason},
        ],
    )
    assert res["dimensions"]["api"]["status"] == verdict.OK
    assert res["dimensions"]["api"]["reason"] == "passed"
    assert res["dimensions"]["api"]["details"]["soft_rejections"] == [f"reject_limit:{reason}"]
    assert res["overall"] == verdict.OK

    # When ONLY reject_limit ran and nothing passed -> INCONCLUSIVE (never false OK)
    only_rl = verdict.assess_api([{"scenario": "reject_limit.json", "status": status, "reason": reason}])
    assert only_rl["status"] == verdict.INCONCLUSIVE
    assert only_rl["reason"] == "reject_limit_only"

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


def test_quality_format_warnings_stay_ok_on_8_of_8_and_preserve_details():
    raw_ok = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        quality={"complete": True, "graded": 8, "correct": 8, "format_warnings": {"beads": "format_warning"}},
    )
    assert raw_ok["dimensions"]["quality"]["status"] == verdict.OK
    assert raw_ok["dimensions"]["quality"]["details"]["format_warnings"] == {"beads": "format_warning"}
    assert raw_ok["overall"] == verdict.OK

    stable_ok = verdict.evaluate(
        api_rows=[{"scenario": "text.json", "status": "PASS"}],
        quality={"status": "STABLE", "graded": 8, "correct": 8, "format_warnings": {"pier": "format_warning"}},
    )
    assert stable_ok["dimensions"]["quality"]["status"] == verdict.OK
    assert stable_ok["dimensions"]["quality"]["details"]["format_warnings"] == {"pier": "format_warning"}
    assert stable_ok["overall"] == verdict.OK


def test_tokens_base_overhead_allows_32_and_warns_above_100():
    # Stable +38 overhead on RoutAPI stays OK with exact overhead recorded in details
    routapi = verdict.assess_tokens(
        {"usage_status": "ok", "input_signal": "no_excess", "output_signal": "no_excess", "reported_short": 68, "local_short": 30}
    )
    assert routapi["status"] == verdict.OK
    assert routapi["details"]["base_overhead"] == 38

    # Overhead > 100 triggers WARNING (input_overhead), never CRITICAL
    bloated = verdict.assess_tokens(
        {"usage_status": "ok", "input_signal": "no_excess", "output_signal": "no_excess", "reported_short": 150, "local_short": 30}
    )
    assert bloated["status"] == verdict.WARNING
    assert bloated["reason"] == "input_overhead"
    assert bloated["details"] == {"base_overhead": 120, "max_base_overhead": 100}

    # Configurable threshold works
    custom = verdict.assess_tokens(
        {"usage_status": "ok", "input_signal": "no_excess", "reported_short": 150, "local_short": 30, "max_base_overhead": 150}
    )
    assert custom["status"] == verdict.OK and custom["details"]["base_overhead"] == 120


def test_dubias_default_max_tokens_is_6144_without_breaking_regular_live_default():
    from types import SimpleNamespace
    from kya import fingerprint_flow, live

    assert fingerprint_flow.DEFAULT_DUBIAS_MAX_TOKENS == 6144

    args_fp = SimpleNamespace(
        api="chat", model="gpt-5.4", base_url=None, gateway_model=None, gateway_auth="native",
        stream_profile="strict", compare=False, route_tag=None, platform=None,
        max_tokens=None, max_calls=3, max_transient_failures=3,
        profile=None, case=None, matrix=False, catalog=None, gateway_chat=False,
        fingerprint_only=True,
    )
    live._prepare(args_fp)
    assert args_fp.max_tokens == 6144

    args_normal = SimpleNamespace(**{**vars(args_fp), "max_tokens": None, "fingerprint_only": False})
    live._prepare(args_normal)
    assert args_normal.max_tokens == 2048


def test_capabilities_summary_and_reference_vs_reverse_proxy_diff():
    ref_rows = [
        {"scenario": "text.json", "status": "PASS"},
        {"scenario": "text.sse", "status": "PASS"},
        {"scenario": "tool.json", "status": "PASS"},
        {"scenario": "tool.sse", "status": "PASS"},
        {"scenario": "limit.json", "status": "PASS"},
        {"scenario": "parallel.json", "status": "PASS"},
        {"scenario": "refs.json", "status": "FAIL", "reason": "http_status"},
        {"scenario": "reject_limit.json", "status": "FAIL", "reason": "expected_rejection"},
    ]
    cand_rows = [
        {"scenario": "text.json", "status": "PASS"},
        {"scenario": "text.sse", "status": "PASS"},
        {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
        {"scenario": "tool.sse", "status": "FAIL", "reason": "http_status"},
        {"scenario": "limit.json", "status": "FAIL", "reason": "limit_not_observed"},
        {"scenario": "parallel.json", "status": "INCONCLUSIVE", "reason": "http_unavailable"},
        {"scenario": "refs.json", "status": "FAIL", "reason": "http_status"},
        {"scenario": "reject_limit.json", "status": "PASS"},
    ]
    diff = verdict.compare_capabilities(ref_rows, cand_rows)
    assert diff["both_supported"] == ["streaming", "text"]
    assert diff["missing_vs_reference"] == {
        "max_tokens_limit": ["limit_not_observed"],
        "tools": ["http_status"],
    }
    assert diff["inconclusive_vs_reference"] == {"parallel_tools": ["http_unavailable"]}
    assert diff["both_unsupported"] == {"schema_refs": ["http_status"]}
    assert diff["reference_only_issues"] == {"reject_invalid_limit": ["expected_rejection"]}
    assert "tools" in diff["summary_line"] and "max_tokens_limit" in diff["summary_line"]


def test_openrouter_latency_parser_cache_and_verdict_70pct_rule():
    from kya import openrouter_latency as orl

    payload = {
        "data": {
            "id": "openai/gpt-5.4",
            "endpoints": [
                {"provider_name": "ProxyA", "latency_last_30m": {"p50": 1.8}, "throughput_last_30m": {"p50": 80}},
                {"provider_name": "OpenAI", "latency_last_30m": {"p50": 1.0}, "throughput_last_30m": {"p50": 120}},
            ],
        }
    }
    bench = orl.parse_endpoints_payload(payload, preferred_providers=["OpenAI"])
    assert bench["provider"] == "OpenAI"
    assert bench["or_ttft_p50_ms"] == 1000.0
    assert bench["or_throughput_p50"] == 120.0

    # Cache respects TTL and returns None cleanly without key
    calls = []
    now = [100.0]
    cache = orl.OpenRouterLatencyCache(
        api_key="or-free-key",
        ttl_sec=60,
        fetcher=lambda slug, key, timeout_sec: (calls.append(slug) or payload),
        clock=lambda: now[0],
    )
    assert cache.get("openai/gpt-5.4")["or_ttft_p50_ms"] == 1000.0
    assert cache.get("openai/gpt-5.4")["or_ttft_p50_ms"] == 1000.0
    assert len(calls) == 1
    now[0] += 61.0
    assert cache.get("openai/gpt-5.4")["or_ttft_p50_ms"] == 1000.0
    assert len(calls) == 2

    # Rolling sample summary
    samples = [
        {"outcome": "ok", "ttft_ms": 2300, "total_ms": 6000, "output_tokens": 163},
        {"outcome": "ok", "ttft_ms": 2400, "total_ms": 6200, "output_tokens": 163},
        {"outcome": "timeout", "ttft_ms": None, "total_ms": 90000, "output_tokens": None},
        {"outcome": "ok", "ttft_ms": 2500, "total_ms": 6400, "output_tokens": 163},
    ]
    med = orl.summarize_monitor_samples(samples, window=5)
    assert med["sample_count"] == 3 and med["our_ttft_p50_ms"] == 2400.0

    # Verdict: >70% degradation and >=500ms floor -> WARNING with notify=True
    degraded = verdict.assess_latency({**bench, **med})
    assert degraded["status"] == verdict.WARNING
    assert degraded["reason"] == "latency_degraded_vs_or"
    assert degraded["details"]["notify"] is True
    assert degraded["details"]["ttft_degradation_pct"] == 140.0

    # Within +70% -> OK even with only 3 samples!
    healthy = verdict.assess_latency({**bench, "sample_count": 3, "our_ttft_p50_ms": 1300.0, "our_eff_tps_p50": 100.0})
    assert healthy["status"] == verdict.OK and healthy["reason"] == "ok_vs_or"

    # Fast model (+80% relative but only +200ms < 500ms floor) -> OK (no false noise!)
    fast_ok = verdict.assess_latency({"sample_count": 3, "or_ttft_p50_ms": 250.0, "our_ttft_p50_ms": 450.0})
    assert fast_ok["status"] == verdict.OK

    # < 3 samples -> INCONCLUSIVE (low_samples)
    few = verdict.assess_latency({**bench, "sample_count": 2, "our_ttft_p50_ms": 2400.0})
    assert few["status"] == verdict.INCONCLUSIVE and few["reason"] == "low_samples"

    # Hard SLA breach still overrides to CRITICAL
    sla = verdict.assess_latency({**bench, **med, "sla_breach": True})
    assert sla["status"] == verdict.CRITICAL and sla["reason"] == "sla_breach"


def test_assess_api_both_unsupported_does_not_turn_candidate_critical():
    ref_rows = [
        {"scenario": "text.json", "status": "PASS"},
        {"scenario": "auto.json", "status": "PASS"},
        {"scenario": "dialogue.json", "status": "PASS"},
        {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
        {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
    ]
    # Candidate fails ONLY on the same forced scenarios as reference -> OK + informational both_unsupported
    cand_clean = [
        {"scenario": "text.json", "status": "PASS"},
        {"scenario": "auto.json", "status": "PASS"},
        {"scenario": "dialogue.json", "status": "PASS"},
        {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
        {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
    ]
    res = verdict.evaluate(api_rows=cand_clean, reference_api_rows=ref_rows)
    assert res["dimensions"]["api"]["status"] == verdict.OK
    assert res["dimensions"]["api"]["details"]["both_unsupported"] == ["tool.json", "required.json"]
    assert res["overall"] == verdict.OK

    # Candidate ALSO fails dialogue.json (which passed on reference) -> CRITICAL with only real failure
    cand_broken = [
        {"scenario": "text.json", "status": "PASS"},
        {"scenario": "dialogue.json", "status": "FAIL", "reason": "wrong_history_answer"},
        {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
        {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
    ]
    res_broken = verdict.evaluate(api_rows=cand_broken, reference_api_rows=ref_rows)
    assert res_broken["dimensions"]["api"]["status"] == verdict.CRITICAL
    assert res_broken["dimensions"]["api"]["reason"] == "wrong_history_answer"
    assert res_broken["dimensions"]["api"]["details"]["failed_scenarios"] == ["dialogue.json"]
    assert res_broken["dimensions"]["api"]["details"]["both_unsupported"] == ["tool.json", "required.json"]

    # If NOTHING passed and only both_unsupported failed -> INCONCLUSIVE (never false OK)
    cand_only_bu = [
        {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
    ]
    res_inc = verdict.assess_api(cand_only_bu, reference_api_rows=ref_rows)
    assert res_inc["status"] == verdict.INCONCLUSIVE
    assert res_inc["reason"] == "both_unsupported"


def test_small_output_excess_softens_to_warning_while_large_and_input_stay_critical():
    # LinkModel live case: local 159, reported 168 (+9, 5.7%) -> WARNING (small_output_excess)
    small = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "input_signal": "no_excess",
            "output_signal": "suspected_excess",
            "output_checks": [
                {"stage": "short", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
                {"stage": "medium", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
                {"stage": "long", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
            ],
        }
    )
    assert small["status"] == verdict.WARNING
    assert small["reason"] == "small_output_excess"
    assert small["details"]["max_output_delta"] == 9
    assert small["details"]["max_output_pct"] == 5.7

    # Large output inflation (+81 tokens / 50.9%) -> still CRITICAL
    large = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "input_signal": "no_excess",
            "output_signal": "suspected_excess",
            "output_checks": [
                {"stage": "short", "reported": 240, "local": 159, "delta": 81, "tolerance": 8, "excess": True},
                {"stage": "medium", "reported": 240, "local": 159, "delta": 81, "tolerance": 8, "excess": True},
            ],
        }
    )
    assert large["status"] == verdict.CRITICAL
    assert large["reason"] == "suspected_excess"

    # High relative excess on a tiny output (+10 on local 20 = 50% > 15%) -> still CRITICAL
    tiny_pct = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "input_signal": "no_excess",
            "output_signal": "suspected_excess",
            "output_checks": [
                {"stage": "short", "reported": 30, "local": 20, "delta": 10, "tolerance": 8, "excess": True},
                {"stage": "medium", "reported": 30, "local": 20, "delta": 10, "tolerance": 8, "excess": True},
            ],
        }
    )
    assert tiny_pct["status"] == verdict.CRITICAL

    # Input suspected_excess is NEVER softened even if output delta is small
    inp_crit = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "input_signal": "suspected_excess",
            "output_signal": "suspected_excess",
            "output_checks": [
                {"stage": "short", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
            ],
        }
    )
    assert inp_crit["status"] == verdict.CRITICAL
    assert inp_crit["reason"] == "suspected_excess"


def test_tokens_reference_comparison_fallback_when_no_tokenizer():
    # Within tolerance vs reference -> OK (ok_vs_reference)
    ok_res = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "has_tokenizer": False,
            "reference_comparison": {
                "scenario": "speed.sse",
                "reference_provider": "requesty",
                "cand_input": 42,
                "ref_input": 40,
                "cand_output": 164,
                "ref_output": 160,
            },
        }
    )
    assert ok_res["status"] == verdict.OK
    assert ok_res["reason"] == "ok_vs_reference"
    assert ok_res["details"]["reference_comparison"]["input"]["delta"] == 2

    # Moderate excess (+18% on 2000 input tokens = +360 -> > 200 warn, <= 500 crit) -> WARNING
    warn_res = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "has_tokenizer": False,
            "reference_comparison": {
                "scenario": "cache.sse",
                "reference_provider": "requesty",
                "cand_input": 2360,
                "ref_input": 2000,
            },
        }
    )
    assert warn_res["status"] == verdict.WARNING
    assert warn_res["reason"] == "token_excess_vs_reference"

    # Heavy inflation (+40% on 2000 input tokens = +800 > 500 crit) -> CRITICAL
    crit_res = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "has_tokenizer": False,
            "reference_comparison": {
                "scenario": "cache.sse",
                "reference_provider": "requesty",
                "cand_input": 2800,
                "ref_input": 2000,
            },
        }
    )
    assert crit_res["status"] == verdict.CRITICAL
    assert crit_res["reason"] == "suspected_excess_vs_reference"

    # Local tokenizer result always takes priority over reference_comparison
    local_wins = verdict.assess_tokens(
        {
            "usage_status": "ok",
            "has_tokenizer": True,
            "input_signal": "no_excess",
            "output_signal": "no_excess",
            "reference_comparison": {
                "scenario": "speed.sse",
                "reference_provider": "requesty",
                "cand_input": 5000,
                "ref_input": 1000,
            },
        }
    )
    assert local_wins["status"] == verdict.OK
    assert local_wins["reason"] == "no_excess"


