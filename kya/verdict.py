"""Pure traffic-light verdict mapping across all 7 KYA directions.

Never calls the network or mutates internal KYA contracts (`kya.live/1`, `kya.trust/1`, `kya.service/1`).
"""

OK = "OK"
WARNING = "WARNING"
CRITICAL = "CRITICAL"
INCONCLUSIVE = "INCONCLUSIVE"
LEVELS = (OK, WARNING, CRITICAL, INCONCLUSIVE)
DIMENSIONS = ("uptime", "latency", "cache", "tokens", "api", "identity", "quality")

_UPTIME_CRITICAL = {"unavailable", "access", "quota", "request", "contract"}
_LATENCY_SLOW = {"slow_ttft", "slow_total", "slow_stream"}
_CACHE_WARNING = {"no_reuse", "partial", "control_hit"}
_IDENTITY_WARNING = {"SINGLE_SIGNAL", "AMBIGUOUS", "REPEATED_SIGNAL", "RECHECK_IDENTITY"}
_IDENTITY_INCONCLUSIVE = {
    "NO_REFERENCE",
    "NO_COVERAGE",
    "INSUFFICIENT",
    "NO_DATA",
    "NOT_EVALUATED",
    "partial",
    "unscorable",
    "not_model",
    "invalid_call",
}


_NON_BLOCKING_API_INCONCLUSIVE = {"missing_reasoning_evidence"}
_SOFT_REJECTION_SCENARIOS = {"reject_limit.json"}
_SOFT_REJECTION_REASONS = {"expected_rejection", "invalid_error", "unrelated_rejection"}

DEFAULT_MAX_BASE_OVERHEAD = 100
DEFAULT_SMALL_OUTPUT_EXCESS_TOKENS = 20
DEFAULT_SMALL_OUTPUT_EXCESS_PCT = 15.0
DEFAULT_REF_TOKEN_WARN_ABS = 20
DEFAULT_REF_TOKEN_WARN_PCT = 10.0
DEFAULT_REF_TOKEN_CRIT_ABS = 50
DEFAULT_REF_TOKEN_CRIT_PCT = 25.0
DEFAULT_OR_DEGRADATION_PCT = 70.0
DEFAULT_OR_MIN_DELTA_MS = 500.0
DEFAULT_OR_MIN_SAMPLES = 3

CAPABILITY_GROUPS = {
    "text": ("text.json",),
    "streaming": ("text.sse",),
    "tools": ("tool.json", "tool.sse"),
    "tool_choice_none": ("no_tool.json", "no_tool.sse"),
    "tool_choice_auto": ("auto.json",),
    "tool_choice_required": ("required.json",),
    "parallel_tools": ("parallel.json", "parallel.sse"),
    "structured_output": ("structured.json", "structured.sse"),
    "schema_refs": ("refs.json", "refs.sse"),
    "usage_accounting": ("usage.json",),
    "max_tokens_limit": ("limit.json",),
    "reject_invalid_limit": ("reject_limit.json",),
    "reasoning": ("reasoning.json", "reasoning.sse"),
    "reasoning_off": ("reasoning_off.json", "reasoning_off.sse"),
    "image": ("image.json", "image.sse"),
    "pdf": ("pdf.json", "pdf.sse"),
    "dialogue": ("dialogue.json", "dialogue.sse"),
}
_SCENARIO_TO_CAPABILITY = {
    scenario: cap for cap, scenarios in CAPABILITY_GROUPS.items() for scenario in scenarios
}


def _dim(status: str, reason: str, details: dict | None = None) -> dict:
    return {"status": status, "reason": reason, "details": details or {}}


def assess_api(
    api_rows=None,
    *,
    trust_report=None,
    reference_api_rows=None,
    excluded_scenarios=None,
) -> dict:
    """Evaluate Layer 1 API compatibility / SSE results into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    if trust_report:
        api_checks = trust_report.get("api_checks") or {}
        if trust_report.get("status") == "API_DIFF" or api_checks.get("status") == "DIFF":
            return _dim(
                CRITICAL,
                "api_diff",
                {"common_failures": list(api_checks.get("common_failures", ()))},
            )
    rows = list(api_rows or ())
    if not rows:
        if trust_report and (trust_report.get("api_checks") or {}).get("status") == "MATCH":
            formats = (trust_report.get("api_checks") or {}).get("tool_input_formats") or {}
            if any("missing" in counts for counts in formats.values()):
                return _dim(WARNING, "tool_input_missing", {"tool_input_formats": formats})
            return _dim(OK, "matched")
        return _dim(INCONCLUSIVE, "no_data")

    def _is_soft_rejection(r):
        return (
            r.get("scenario") in _SOFT_REJECTION_SCENARIOS
            and r.get("status") in ("FAIL", "INCONCLUSIVE")
            and r.get("reason") in _SOFT_REJECTION_REASONS
        )

    excluded_set = set(excluded_scenarios or ())

    def _is_catalog_excluded(r):
        return (
            bool(excluded_set)
            and r.get("scenario") in excluded_set
            and r.get("status") in ("FAIL", "INCONCLUSIVE")
            and not _is_soft_rejection(r)
        )

    ref_failed_scenarios = {
        r.get("scenario")
        for r in (reference_api_rows or ())
        if r.get("scenario") and r.get("status") == "FAIL" and not _is_soft_rejection(r)
    }

    def _is_both_unsupported(r):
        return (
            bool(ref_failed_scenarios)
            and r.get("status") == "FAIL"
            and not _is_soft_rejection(r)
            and not _is_catalog_excluded(r)
            and r.get("scenario") in ref_failed_scenarios
        )

    soft_rejections = [r for r in rows if _is_soft_rejection(r)]
    catalog_excluded = [r for r in rows if _is_catalog_excluded(r)]
    cat_excluded_scenarios = [r.get("scenario") for r in catalog_excluded if r.get("scenario")]
    both_unsupported = [r for r in rows if _is_both_unsupported(r)]
    bu_scenarios = [r.get("scenario") for r in both_unsupported if r.get("scenario")]
    failed = [
        r
        for r in rows
        if r.get("status") == "FAIL"
        and not _is_soft_rejection(r)
        and not _is_catalog_excluded(r)
        and not _is_both_unsupported(r)
    ]
    if failed:
        first_reason = failed[0].get("reason") or "api_failed"
        fail_details = {"failed_scenarios": [r.get("scenario") for r in failed]}
        if bu_scenarios:
            fail_details["both_unsupported"] = bu_scenarios
        if cat_excluded_scenarios:
            fail_details["excluded_by_catalog"] = cat_excluded_scenarios
        return _dim(CRITICAL, first_reason, fail_details)

    non_blocking = [
        r
        for r in rows
        if r.get("status") == "INCONCLUSIVE"
        and r.get("reason") in _NON_BLOCKING_API_INCONCLUSIVE
        and not _is_catalog_excluded(r)
    ]
    incomplete = [
        r
        for r in rows
        if (
            r.get("status") in ("INCONCLUSIVE", "INCOMPLETE")
            and r.get("reason") not in _NON_BLOCKING_API_INCONCLUSIVE
            and not _is_soft_rejection(r)
            and not _is_catalog_excluded(r)
        )
        or (r.get("status") == "SKIPPED" and r.get("reason") == "target_stopped")
    ]
    passed = [r for r in rows if r.get("status") == "PASS"]
    if incomplete:
        reasons = [r.get("reason") for r in incomplete if r.get("reason")]
        inc_details = {"incomplete_scenarios": [r.get("scenario") for r in incomplete], "passed": len(passed)}
        if bu_scenarios:
            inc_details["both_unsupported"] = bu_scenarios
        if cat_excluded_scenarios:
            inc_details["excluded_by_catalog"] = cat_excluded_scenarios
        return _dim(
            INCONCLUSIVE,
            reasons[0] if reasons else "incomplete_api",
            inc_details,
        )
    soft_notes = [f"reject_limit:{r.get('reason')}" for r in soft_rejections]
    if not passed:
        if non_blocking:
            reasons = [r.get("reason") for r in non_blocking if r.get("reason")]
            nb_details = {"incomplete_scenarios": [r.get("scenario") for r in non_blocking], "passed": 0}
            if bu_scenarios:
                nb_details["both_unsupported"] = bu_scenarios
            if cat_excluded_scenarios:
                nb_details["excluded_by_catalog"] = cat_excluded_scenarios
            if soft_notes:
                nb_details["soft_rejections"] = soft_notes
            return _dim(
                INCONCLUSIVE,
                reasons[0] if reasons else "missing_reasoning_evidence",
                nb_details,
            )
        if bu_scenarios:
            bu_details = {"both_unsupported": bu_scenarios, "passed": 0}
            if cat_excluded_scenarios:
                bu_details["excluded_by_catalog"] = cat_excluded_scenarios
            if soft_notes:
                bu_details["soft_rejections"] = soft_notes
            return _dim(INCONCLUSIVE, "both_unsupported", bu_details)
        if cat_excluded_scenarios:
            ce_details = {"excluded_by_catalog": cat_excluded_scenarios, "passed": 0}
            if soft_notes:
                ce_details["soft_rejections"] = soft_notes
            return _dim(INCONCLUSIVE, "excluded_by_catalog", ce_details)
        if soft_notes:
            return _dim(INCONCLUSIVE, "reject_limit_only", {"soft_rejections": soft_notes, "passed": 0})
        return _dim(INCONCLUSIVE, "no_executed_scenarios")

    warnings = []
    for r in passed:
        if r.get("reasoning_encrypted_mismatch"):
            warnings.append("reasoning_encrypted_mismatch")
        if r.get("tool_input_format") == "missing":
            warnings.append("tool_input_missing")
        if r.get("stream_adjustments"):
            warnings.append("litellm_stream_adjustments")
    details = {"passed": len(passed)}
    if non_blocking:
        details["unconfirmed_reasoning"] = [r.get("scenario") for r in non_blocking]
    if bu_scenarios:
        details["both_unsupported"] = bu_scenarios
    if cat_excluded_scenarios:
        details["excluded_by_catalog"] = cat_excluded_scenarios
    if soft_notes:
        details["soft_rejections"] = soft_notes
    unique_warnings = list(dict.fromkeys(warnings))
    if unique_warnings:
        return _dim(WARNING, unique_warnings[0], {**details, "warnings": unique_warnings})
    return _dim(OK, "passed", details)


def assess_quality(quality_data=None, *, trust_report=None) -> dict:
    """Evaluate Layer 2 Quality score / trend into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    data = quality_data if quality_data is not None else (trust_report.get("quality") if trust_report else None)
    if not data:
        return _dim(INCONCLUSIVE, "no_quality_history")

    status = str(data.get("status") or data.get("state") or "").upper()
    signal = str(data.get("signal") or "").lower()
    format_warnings = data.get("format_warnings") or {}

    if (trust_report and trust_report.get("status") == "QUALITY_DROP") or status in ("DROP", "QUALITY_DROP"):
        return _dim(
            CRITICAL,
            "quality_drop",
            {"missed_stable": list(data.get("missed_stable", ())), "correct": data.get("correct")},
        )
    if status == "WATCH" or signal == "watch":
        return _dim(
            WARNING,
            "quality_watch",
            {"missed_stable": list(data.get("missed_stable", ())), "correct": data.get("correct")},
        )
    if status in ("LEARNING", "WEAK_REFERENCE", "INCOMPLETE", "STALE", "NO_DATA"):
        return _dim(INCONCLUSIVE, status.lower(), {"correct": data.get("correct"), "graded": data.get("graded")})
    if signal in ("learning", "weak_reference", "incomplete"):
        return _dim(INCONCLUSIVE, signal, {"correct": data.get("correct"), "graded": data.get("graded")})

    # Raw quality.score() dict without trend status:
    if not status and "complete" in data:
        if not data["complete"]:
            return _dim(INCONCLUSIVE, "incomplete", {"graded": data.get("graded"), "missing": data.get("missing")})
        if data.get("correct", 0) < data.get("graded", 0):
            return _dim(WARNING, "quality_errors", {"correct": data["correct"], "graded": data["graded"]})
        details = {"correct": data["correct"], "graded": data["graded"]}
        if format_warnings:
            details["format_warnings"] = dict(format_warnings)
        return _dim(OK, "ok", details)

    if status in ("STABLE", "CLEAR") or signal == "clear":
        details = {"correct": data.get("correct"), "graded": data.get("graded")}
        if format_warnings:
            details["format_warnings"] = dict(format_warnings)
        return _dim(OK, "stable", details)

    return _dim(INCONCLUSIVE, "no_quality_history")


def assess_identity(identity_data=None, *, trust_report=None) -> dict:
    """Evaluate Layer 3 Model Identity / Dubias into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    if trust_report and trust_report.get("status") == "SUSPECTED_SUBSTITUTION":
        fp = trust_report.get("fingerprint") or {}
        return _dim(
            CRITICAL,
            "suspected_substitution",
            {"alternatives": fp.get("alternatives", {}), "scored": fp.get("scored"), "runs": fp.get("runs")},
        )

    data = identity_data if identity_data is not None else (
        trust_report.get("fingerprint") if trust_report else None
    )
    if not data:
        if trust_report and trust_report.get("status") == "RECHECK_IDENTITY":
            return _dim(WARNING, "recheck_identity")
        return _dim(INCONCLUSIVE, "no_data")

    verdict = data.get("verdict") or data.get("decision") or data.get("ranking") or data.get("status")
    scored = data.get("scored")
    runs = data.get("runs")
    alternatives = data.get("alternatives") or {}
    unscored_reason = data.get("unscored_reason")

    if verdict == "SUSPECTED_SUBSTITUTION":
        return _dim(CRITICAL, "suspected_substitution", {"alternatives": alternatives, "scored": scored, "runs": runs})

    if verdict in _IDENTITY_WARNING or (trust_report and trust_report.get("status") == "RECHECK_IDENTITY"):
        reason = str(verdict or "recheck_identity").lower()
        return _dim(WARNING, reason, {"alternatives": alternatives, "scored": scored, "runs": runs})

    if verdict == "MIXED":
        return _dim(WARNING, "mixed_leaders", {"scored": scored, "runs": runs})

    if verdict in _IDENTITY_INCONCLUSIVE or unscored_reason:
        reason = unscored_reason or str(verdict or "incomplete_dubias").lower()
        return _dim(INCONCLUSIVE, reason, {"scored": scored, "runs": runs})

    if verdict in ("CONSISTENT", "CLAIM_LEADS", "scored"):
        if scored is not None and scored < 3:
            return _dim(INCONCLUSIVE, "insufficient_series", {"scored": scored, "runs": runs})
        return _dim(OK, "consistent", {"scored": scored, "runs": runs})

    return _dim(INCONCLUSIVE, "incomplete_dubias", {"scored": scored, "runs": runs})


def assess_uptime(monitor_data=None) -> dict:
    """Evaluate Layer 4 Uptime state into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    if not monitor_data:
        return _dim(INCONCLUSIVE, "no_data")
    state = monitor_data.get("state") or monitor_data.get("status") or "unknown"
    if state in _UPTIME_CRITICAL:
        return _dim(CRITICAL, state)
    if state in ("single_failure", "degraded") or monitor_data.get("single_failure"):
        return _dim(WARNING, "single_failure")
    if state == "healthy":
        return _dim(OK, "healthy", {"availability_pct": monitor_data.get("availability_pct")})
    return _dim(INCONCLUSIVE, state if state in ("unknown", "missed", "budget", "config") else "unknown")


def assess_latency(monitor_data=None) -> dict:
    """Evaluate Layer 4 Latency state (including optional OpenRouter benchmark comparison)."""
    if not monitor_data:
        return _dim(INCONCLUSIVE, "no_data")
    if monitor_data.get("sla_breach"):
        return _dim(CRITICAL, "sla_breach", {"state": monitor_data.get("state")})

    # Optional external OpenRouter benchmark check (>70% degradation + absolute floor -> WARNING + notify).
    or_ttft = monitor_data.get("or_ttft_p50_ms")
    or_tps = monitor_data.get("or_throughput_p50")
    if or_ttft is not None or or_tps is not None:
        sample_count = monitor_data.get("sample_count")
        min_samples = monitor_data.get("min_or_samples", DEFAULT_OR_MIN_SAMPLES)
        if sample_count is not None and sample_count < min_samples and not monitor_data.get("has_manual_limit"):
            return _dim(INCONCLUSIVE, "low_samples", {"sample_count": sample_count, "required": min_samples})
        pct_limit = float(monitor_data.get("degradation_pct", DEFAULT_OR_DEGRADATION_PCT))
        ratio = 1.0 + pct_limit / 100.0
        min_delta_ms = float(monitor_data.get("min_delta_ms", DEFAULT_OR_MIN_DELTA_MS))

        our_ttft = monitor_data.get("our_ttft_p50_ms")
        our_tps = monitor_data.get("our_eff_tps_p50")
        details = {"sample_count": sample_count}
        ttft_degraded = False
        tps_degraded = False

        if type(our_ttft) in (int, float) and type(or_ttft) in (int, float) and or_ttft > 0:
            ttft_pct = round((our_ttft - or_ttft) / or_ttft * 100.0, 1)
            details.update(
                our_ttft_p50_ms=our_ttft,
                or_ttft_p50_ms=or_ttft,
                ttft_degradation_pct=ttft_pct,
            )
            if our_ttft > or_ttft * ratio and (our_ttft - or_ttft) >= min_delta_ms:
                ttft_degraded = True

        if type(our_tps) in (int, float) and type(or_tps) in (int, float) and our_tps > 0 and or_tps > 0:
            # Time increase >70% corresponds to throughput dropping below or_tps / 1.7.
            time_increase_pct = round((or_tps / our_tps - 1.0) * 100.0, 1)
            details.update(
                our_eff_tps_p50=our_tps,
                or_throughput_p50=or_tps,
                throughput_time_increase_pct=time_increase_pct,
            )
            if our_tps < or_tps / ratio:
                tps_degraded = True

        if ttft_degraded or tps_degraded:
            details["notify"] = True
            return _dim(WARNING, "latency_degraded_vs_or", details)
        if "our_ttft_p50_ms" in details or "our_eff_tps_p50" in details:
            return _dim(OK, "ok_vs_or", details)

    state = monitor_data.get("state") or monitor_data.get("status")
    if state in _LATENCY_SLOW:
        return _dim(WARNING, state)
    sample_count = monitor_data.get("sample_count")
    has_manual_limit = bool(monitor_data.get("has_manual_limit"))
    if sample_count is not None and sample_count < 8 and not has_manual_limit:
        return _dim(INCONCLUSIVE, "low_samples", {"sample_count": sample_count, "required": 8})
    if state in ("healthy", "ok"):
        return _dim(OK, "ok", {"sample_count": sample_count})
    return _dim(INCONCLUSIVE, "no_data")


def assess_cache(cache_data=None) -> dict:
    """Evaluate Layer 4 Cache hit rate into OK / WARNING / INCONCLUSIVE (never CRITICAL)."""
    if not cache_data:
        return _dim(INCONCLUSIVE, "no_data")
    status = cache_data.get("status") or cache_data.get("state")
    if status == "reuse":
        return _dim(OK, "reuse", {"hit_rate_pct": cache_data.get("hit_rate_pct")})
    if status in _CACHE_WARNING:
        return _dim(WARNING, status, {"hit_rate_pct": cache_data.get("hit_rate_pct")})
    if cache_data.get("read_known") == 0 or status == "unknown":
        return _dim(INCONCLUSIVE, "no_cache_counter")
    return _dim(INCONCLUSIVE, "no_data")


def _assess_tokens_vs_reference(ref_cmp: dict, extra: dict) -> dict | None:
    """Fallback comparison of candidate reported tokens against a reference provider when no tokenizer exists."""
    if not isinstance(ref_cmp, dict):
        return None
    sides = {}
    verdicts = []
    for side, cand_key, ref_key in (
        ("input", "cand_input", "ref_input"),
        ("output", "cand_output", "ref_output"),
    ):
        cand = ref_cmp.get(cand_key)
        ref = ref_cmp.get(ref_key)
        if type(cand) is not int or type(ref) is not int or ref <= 0 or cand < 0:
            continue
        delta = cand - ref
        pct = round(delta / ref * 100.0, 1)
        warn_lim = max(DEFAULT_REF_TOKEN_WARN_ABS, int((ref * DEFAULT_REF_TOKEN_WARN_PCT + 99) // 100))
        crit_lim = max(DEFAULT_REF_TOKEN_CRIT_ABS, int((ref * DEFAULT_REF_TOKEN_CRIT_PCT + 99) // 100))
        under_lim = max(DEFAULT_REF_TOKEN_WARN_ABS, int((ref * 15.0 + 99) // 100))
        if delta > crit_lim:
            verdict_side = "critical"
        elif delta > warn_lim:
            verdict_side = "warning"
        elif delta < -under_lim:
            verdict_side = "inconsistent"
        else:
            verdict_side = "ok"
        sides[side] = {
            "candidate": cand,
            "reference": ref,
            "delta": delta,
            "pct": pct,
            "status": verdict_side,
        }
        verdicts.append(verdict_side)

    if not verdicts:
        return None

    details = {
        **extra,
        "reference_comparison": {
            "scenario": ref_cmp.get("scenario"),
            "reference_provider": ref_cmp.get("reference_provider"),
            **sides,
        },
    }
    if "critical" in verdicts:
        return _dim(CRITICAL, "suspected_excess_vs_reference", details)
    if "warning" in verdicts:
        return _dim(WARNING, "token_excess_vs_reference", details)
    if "inconsistent" in verdicts:
        return _dim(WARNING, "inconsistent_vs_reference", details)
    return _dim(OK, "ok_vs_reference", details)


def assess_tokens(tokens_data=None, *, max_base_overhead: int = DEFAULT_MAX_BASE_OVERHEAD) -> dict:
    """Evaluate Layer 4 Token usage into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    if not tokens_data:
        return _dim(INCONCLUSIVE, "no_data")
    usage_status = tokens_data.get("usage_status")
    usage_warning = tokens_data.get("usage_warning")
    input_signal = tokens_data.get("input_signal")
    output_signal = tokens_data.get("output_signal")
    signals = {input_signal, output_signal}

    base_overhead = tokens_data.get("base_overhead")
    if base_overhead is None:
        rep_short = tokens_data.get("reported_short")
        loc_short = tokens_data.get("local_short")
        if type(rep_short) is int and type(loc_short) is int:
            base_overhead = rep_short - loc_short
    limit = tokens_data.get("max_base_overhead", max_base_overhead)
    extra = {"base_overhead": base_overhead} if base_overhead is not None else {}

    if input_signal == "suspected_excess":
        return _dim(CRITICAL, "suspected_excess", extra)
    if output_signal == "suspected_excess":
        output_checks = [
            c
            for c in (tokens_data.get("output_checks") or ())
            if isinstance(c, dict) and c.get("excess")
        ]
        max_small_delta = tokens_data.get("max_small_output_delta", DEFAULT_SMALL_OUTPUT_EXCESS_TOKENS)
        max_small_pct = tokens_data.get("max_small_output_pct", DEFAULT_SMALL_OUTPUT_EXCESS_PCT)
        if output_checks and all(
            type(c.get("delta")) is int and type(c.get("local")) is int and c["local"] > 0
            for c in output_checks
        ):
            max_delta = max(c["delta"] for c in output_checks)
            max_pct = max(c["delta"] / c["local"] * 100.0 for c in output_checks)
            if max_delta <= max_small_delta and max_pct <= max_small_pct:
                return _dim(
                    WARNING,
                    "small_output_excess",
                    {
                        **extra,
                        "max_output_delta": max_delta,
                        "max_output_pct": round(max_pct, 1),
                        "max_small_output_delta": max_small_delta,
                        "max_small_output_pct": max_small_pct,
                    },
                )
        return _dim(CRITICAL, "suspected_excess", extra)
    if usage_status == "invalid":
        return _dim(CRITICAL, "invalid_usage", extra)
    if "isolated" in signals:
        return _dim(WARNING, "isolated", extra)
    if "inconsistent" in signals:
        return _dim(WARNING, "inconsistent", extra)
    if usage_warning == "mirror_zero_usage":
        return _dim(WARNING, "mirror_zero_usage", extra)
    if type(base_overhead) is int and base_overhead > limit:
        return _dim(WARNING, "input_overhead", {"base_overhead": base_overhead, "max_base_overhead": limit})
    if "no_excess" in signals:
        return _dim(OK, "no_excess", extra)
    if usage_status == "missing":
        return _dim(INCONCLUSIVE, "missing_usage", extra)
    if tokens_data.get("has_tokenizer") is False or (
        usage_status == "ok" and signals <= {None, "unknown"}
    ):
        ref_cmp = tokens_data.get("reference_comparison")
        if ref_cmp:
            ref_res = _assess_tokens_vs_reference(ref_cmp, extra)
            if ref_res is not None:
                return ref_res
        return _dim(INCONCLUSIVE, "no_tokenizer", extra)
    return _dim(INCONCLUSIVE, "no_data", extra)


def summarize_capabilities(api_rows) -> dict:
    """Summarize extended API rows into concise router-ready capability flags and unsupported features."""
    grouped: dict[str, list[dict]] = {}
    for row in api_rows or ():
        scen = row.get("scenario")
        if not scen:
            continue
        cap = _SCENARIO_TO_CAPABILITY.get(scen, scen)
        grouped.setdefault(cap, []).append(row)

    capabilities = {}
    supported, unsupported, inconclusive = [], {}, []
    for cap, rows in grouped.items():
        statuses = [r.get("status") for r in rows]
        if all(s == "SKIPPED" for s in statuses):
            capabilities[cap] = {"status": "skipped", "reasons": [], "scenarios": [r.get("scenario") for r in rows]}
            continue
        failed = [r for r in rows if r.get("status") == "FAIL"]
        if failed:
            reasons = list(dict.fromkeys(r.get("reason") or "failed" for r in failed))
            capabilities[cap] = {"status": "unsupported", "reasons": reasons, "scenarios": [r.get("scenario") for r in failed]}
            unsupported[cap] = reasons
            continue
        incomp = [
            r
            for r in rows
            if r.get("status") in ("INCONCLUSIVE", "INCOMPLETE")
            or (r.get("status") == "SKIPPED" and r.get("reason") == "target_stopped")
        ]
        if incomp:
            reasons = list(dict.fromkeys(r.get("reason") or "inconclusive" for r in incomp))
            capabilities[cap] = {"status": "inconclusive", "reasons": reasons, "scenarios": [r.get("scenario") for r in incomp]}
            inconclusive.append(cap)
            continue
        capabilities[cap] = {"status": "supported", "reasons": [], "scenarios": [r.get("scenario") for r in rows]}
        supported.append(cap)

    return {
        "capabilities": capabilities,
        "supported": supported,
        "unsupported": unsupported,
        "inconclusive": inconclusive,
    }


def compare_capabilities(reference_rows, candidate_rows) -> dict:
    """Compare a candidate/reverse-proxy against a reference gateway to highlight missing router features."""
    ref = summarize_capabilities(reference_rows)
    cand = summarize_capabilities(candidate_rows)
    ref_caps, cand_caps = ref["capabilities"], cand["capabilities"]

    missing_vs_reference = {}
    inconclusive_vs_reference = {}
    both_supported = []
    both_unsupported = {}
    reference_only_issues = {}

    for cap in sorted(set(ref_caps) | set(cand_caps)):
        r_info = ref_caps.get(cap)
        c_info = cand_caps.get(cap)
        r_st = r_info["status"] if r_info else None
        c_st = c_info["status"] if c_info else None
        if r_st == "supported" and c_st == "supported":
            both_supported.append(cap)
        elif r_st == "supported" and c_st == "unsupported":
            missing_vs_reference[cap] = list(c_info["reasons"])
        elif r_st == "supported" and c_st == "inconclusive":
            inconclusive_vs_reference[cap] = list(c_info["reasons"])
        elif r_st == "unsupported" and c_st == "unsupported":
            both_unsupported[cap] = sorted(set(r_info["reasons"]) | set(c_info["reasons"]))
        elif r_st == "unsupported":
            reference_only_issues[cap] = list(r_info["reasons"])

    if missing_vs_reference:
        parts = [f"{cap} ({', '.join(reasons)})" for cap, reasons in missing_vs_reference.items()]
        summary_line = "missing vs reference: " + ", ".join(parts)
    else:
        summary_line = "matches reference on all tested capabilities"

    return {
        "missing_vs_reference": missing_vs_reference,
        "inconclusive_vs_reference": inconclusive_vs_reference,
        "both_supported": both_supported,
        "both_unsupported": both_unsupported,
        "reference_only_issues": reference_only_issues,
        "reference": ref,
        "candidate": cand,
        "summary_line": summary_line,
    }


def _trust_inconclusive_reason(trust_report: dict) -> str:
    if trust_report.get("reason"):
        return trust_report["reason"]
    if trust_report.get("fresh") is False:
        return "stale"
    if trust_report.get("hosting_conflict"):
        return "hosting_conflict"
    if not trust_report.get("controls"):
        return "no_bank"
    fp = trust_report.get("fingerprint") or {}
    if fp.get("scored", 0) < 3:
        return "incomplete_dubias"
    q = trust_report.get("quality") or {}
    if q.get("status") != "STABLE":
        return "no_quality_history"
    return "inconclusive"


def evaluate(
    *,
    api_rows=None,
    reference_api_rows=None,
    excluded_scenarios=None,
    quality=None,
    identity=None,
    trust=None,
    uptime=None,
    latency=None,
    cache=None,
    tokens=None,
    fresh: bool | None = None,
    hosting_conflict: bool | None = None,
) -> dict:
    """Compute per-direction statuses and the overall provider x model status (Rule 2)."""
    dims = {
        "uptime": assess_uptime(uptime),
        "latency": assess_latency(latency),
        "cache": assess_cache(cache),
        "tokens": assess_tokens(tokens),
        "api": assess_api(
            api_rows,
            trust_report=trust,
            reference_api_rows=reference_api_rows,
            excluded_scenarios=excluded_scenarios,
        ),
        "identity": assess_identity(identity, trust_report=trust),
        "quality": assess_quality(quality, trust_report=trust),
    }

    if fresh is None and trust is not None:
        fresh = trust.get("fresh")
    if hosting_conflict is None and trust is not None:
        hosting_conflict = trust.get("hosting_conflict")

    statuses = {name: info["status"] for name, info in dims.items()}
    checked = sum(status != INCONCLUSIVE for status in statuses.values())
    coverage = {"checked": checked, "total": len(DIMENSIONS)}

    reasons = []
    if any(s == CRITICAL for s in statuses.values()):
        overall = CRITICAL
        reasons = [f"{name}:{dims[name]['reason']}" for name in DIMENSIONS if dims[name]["status"] == CRITICAL]
    elif fresh is False:
        overall = INCONCLUSIVE
        reasons = ["stale"]
    elif hosting_conflict is True:
        overall = INCONCLUSIVE
        reasons = ["hosting_conflict"]
    elif any(s == WARNING for s in statuses.values()):
        overall = WARNING
        reasons = [f"{name}:{dims[name]['reason']}" for name in DIMENSIONS if dims[name]["status"] == WARNING]
    elif statuses["api"] == OK:
        overall = OK
        reasons = [f"{name}:{dims[name]['reason']}" for name in DIMENSIONS if dims[name]["status"] == INCONCLUSIVE]
    else:
        overall = INCONCLUSIVE
        if trust and trust.get("status") == "INCONCLUSIVE":
            reasons.append(_trust_inconclusive_reason(trust))
        for name in DIMENSIONS:
            if dims[name]["status"] == INCONCLUSIVE and dims[name]["reason"] != "no_data":
                code = f"{name}:{dims[name]['reason']}"
                if code not in reasons:
                    reasons.append(code)
        if not reasons:
            reasons = ["api_not_verified"]

    return {
        "overall": overall,
        "coverage": coverage,
        "reasons": reasons,
        "dimensions": dims,
    }
