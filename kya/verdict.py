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


def _dim(status: str, reason: str, details: dict | None = None) -> dict:
    return {"status": status, "reason": reason, "details": details or {}}


def assess_api(api_rows=None, *, trust_report=None) -> dict:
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

    soft_rejections = [r for r in rows if _is_soft_rejection(r)]
    failed = [r for r in rows if r.get("status") == "FAIL" and not _is_soft_rejection(r)]
    if failed:
        first_reason = failed[0].get("reason") or "api_failed"
        return _dim(
            CRITICAL,
            first_reason,
            {"failed_scenarios": [r.get("scenario") for r in failed]},
        )

    non_blocking = [
        r
        for r in rows
        if r.get("status") == "INCONCLUSIVE" and r.get("reason") in _NON_BLOCKING_API_INCONCLUSIVE
    ]
    incomplete = [
        r
        for r in rows
        if (
            r.get("status") in ("INCONCLUSIVE", "INCOMPLETE")
            and r.get("reason") not in _NON_BLOCKING_API_INCONCLUSIVE
            and not _is_soft_rejection(r)
        )
        or (r.get("status") == "SKIPPED" and r.get("reason") == "target_stopped")
    ]
    passed = [r for r in rows if r.get("status") == "PASS"]
    if incomplete:
        reasons = [r.get("reason") for r in incomplete if r.get("reason")]
        return _dim(
            INCONCLUSIVE,
            reasons[0] if reasons else "incomplete_api",
            {"incomplete_scenarios": [r.get("scenario") for r in incomplete], "passed": len(passed)},
        )
    if not passed:
        if soft_rejections:
            return _dim(
                WARNING,
                f"reject_limit:{soft_rejections[0].get('reason')}",
                {"warnings": [f"reject_limit:{r.get('reason')}" for r in soft_rejections], "passed": 0},
            )
        if non_blocking:
            reasons = [r.get("reason") for r in non_blocking if r.get("reason")]
            return _dim(
                INCONCLUSIVE,
                reasons[0] if reasons else "missing_reasoning_evidence",
                {"incomplete_scenarios": [r.get("scenario") for r in non_blocking], "passed": 0},
            )
        return _dim(INCONCLUSIVE, "no_executed_scenarios")

    warnings = []
    for r in passed:
        if r.get("reasoning_encrypted_mismatch"):
            warnings.append("reasoning_encrypted_mismatch")
        if r.get("tool_input_format") == "missing":
            warnings.append("tool_input_missing")
        if r.get("stream_adjustments"):
            warnings.append("litellm_stream_adjustments")
    for r in soft_rejections:
        warnings.append(f"reject_limit:{r.get('reason')}")
    details = {"passed": len(passed)}
    if non_blocking:
        details["unconfirmed_reasoning"] = [r.get("scenario") for r in non_blocking]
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
        if format_warnings:
            return _dim(WARNING, "format_warning", {"format_warnings": dict(format_warnings)})
        return _dim(OK, "ok", {"correct": data["correct"], "graded": data["graded"]})

    if status in ("STABLE", "CLEAR") or signal == "clear":
        if format_warnings:
            return _dim(WARNING, "format_warning", {"format_warnings": dict(format_warnings)})
        return _dim(OK, "stable", {"correct": data.get("correct"), "graded": data.get("graded")})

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
    """Evaluate Layer 4 Latency state into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    if not monitor_data:
        return _dim(INCONCLUSIVE, "no_data")
    if monitor_data.get("sla_breach"):
        return _dim(CRITICAL, "sla_breach", {"state": monitor_data.get("state")})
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


def assess_tokens(tokens_data=None) -> dict:
    """Evaluate Layer 4 Token usage into OK / WARNING / CRITICAL / INCONCLUSIVE."""
    if not tokens_data:
        return _dim(INCONCLUSIVE, "no_data")
    usage_status = tokens_data.get("usage_status")
    usage_warning = tokens_data.get("usage_warning")
    signals = {tokens_data.get("input_signal"), tokens_data.get("output_signal")}

    if "suspected_excess" in signals:
        return _dim(CRITICAL, "suspected_excess")
    if usage_status == "invalid":
        return _dim(CRITICAL, "invalid_usage")
    if "isolated" in signals:
        return _dim(WARNING, "isolated")
    if "inconsistent" in signals:
        return _dim(WARNING, "inconsistent")
    if usage_warning == "mirror_zero_usage":
        return _dim(WARNING, "mirror_zero_usage")
    if "no_excess" in signals:
        return _dim(OK, "no_excess")
    if usage_status == "missing":
        return _dim(INCONCLUSIVE, "missing_usage")
    if tokens_data.get("has_tokenizer") is False or (
        usage_status == "ok" and signals <= {None, "unknown"}
    ):
        return _dim(INCONCLUSIVE, "no_tokenizer")
    return _dim(INCONCLUSIVE, "no_data")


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
        "api": assess_api(api_rows, trust_report=trust),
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
