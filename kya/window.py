"""Descriptive changes between adjacent, disjoint windows of one immutable probe."""

from fractions import Fraction
from math import sqrt


def _delta(old, new):
    return None if old is None or new is None else round(new - old, 6)


def _bounds(passed, n):
    """Wilson interval for a proportion, used only as a screen for human review."""
    z = 1.96
    center = passed + z * z / 2
    radius = z * sqrt(passed * (1 - passed / n) + z * z / 4)
    return (center - radius) / (n + z * z), (center + radius) / (n + z * z)


def _weaker(old, new, n):
    if min(old[n], new[n]) < 20:
        return False
    return _bounds(new["passed"], new[n])[1] < _bounds(old["passed"], old[n])[0]


def _cache(old, new):
    # A missing read field can turn a rate into a lower bound. Keep both raw summaries.
    if any(c["read_unknown"] or c["missing_usage"] or c["invalid_usage"] for c in (old, new)):
        return None
    return {
        "hit_rate_pp": _delta(old["hit_rate_pct"], new["hit_rate_pct"]),
        "read_share_pp": _delta(old["read_share_pct"], new["read_share_pct"]),
    }


def _price(old, new):
    # Compare like-for-like per-call averages only when every exchange was priced.
    if any(not c["attempts"] or c["unconfirmed_runs"] or c["priced"] != c["attempts"] for c in (old, new)):
        return None
    base = Fraction(old["expected_usd"]) * new["attempts"]
    cost = Fraction(new["expected_usd"]) * old["attempts"]
    return float(round(100 * (cost - base) / base, 6)) if base else None


def compare(previous, current):
    """Only time-local aggregates. Never project the current alarm or reference into the past."""
    old = {
        k: previous[k]
        for k in (
            "samples",
            "executed",
            "passed",
            "outcomes",
            "success_pct",
            "availability_pct",
            "availability_n",
            "headers_ms",
            "ttft_ms",
            "total_ms",
            "tps",
            "stream_tps",
        )
    }
    changes = {
        "success_pp": _delta(old["success_pct"], current["success_pct"]),
        "availability_pp": _delta(old["availability_pct"], current["availability_pct"]),
    }
    review = []
    if _weaker(old, current, "availability_n"):
        review.append("availability_drop")
    elif _weaker(old, current, "executed"):
        review.append("success_drop")
    for key in ("headers_ms", "ttft_ms", "total_ms", "tps", "stream_tps"):
        a, b = old[key], current[key]
        rank = "p50" if key.endswith("tps") else "p95"
        changes[f"{key}_{rank}"] = _delta(a[rank], b[rank])
        if min(a["n"], b["n"]) < 20:
            continue
        if key.endswith("tps"):
            if b[rank] < a[rank] / 2:
                review.append(key + "_drop")
        elif b[rank] > a[rank] + max(a[rank], 250):
            review.append(key + "_rise")
    if "economics" in previous:
        a, b = previous["economics"], current["economics"]
        old["economics"] = {
            k: a[k]
            for k in (
                "attempts",
                "priced",
                "expected_usd",
                "unconfirmed_runs",
                "overrun_runs",
                "signals",
                "cache",
                "initial",
                "warm",
                "control",
                "cache_statuses",
            )
            if k in a
        }
        complete = all(
            t["passed"] == t["executed"] and not t["economics"]["unconfirmed_runs"]
            for t in (previous, current)
        )
        changes["expected_usd_per_call_pct"] = _price(a, b) if complete else None
        for group in ("cache", "warm"):
            if group in a:
                changes[group] = _cache(a[group], b[group]) if complete else None
        if not complete:
            changes["economics_gap"] = "incomplete_series"
    if "quality" in previous:
        a, b = previous["quality"], current["quality"]
        old["quality"] = {
            k: a[k]
            for k in (
                "complete_runs",
                "partial_runs",
                "unconfirmed_runs",
                "correct",
                "graded",
                "accuracy_pct",
                "errors_by_task",
            )
        }
        changes["accuracy_pp"] = _delta(a["accuracy_pct"], b["accuracy_pct"])
    return {"previous": old, "delta": changes, "review": review}
