"""Summaries and alerts for one endpoint, model, API and scenario, oldest sample first."""

import math
from collections import Counter, deque
from statistics import median

HISTORY = 22  # Up to 20 reference slots plus a pair of confirming observations.
_METRICS = ("headers_ms", "ttft_ms", "total_ms", "tps", "stream_tps")
_UNAVAILABLE = {"timeout", "network", "upstream", "stream"}
_NOT_SENT = {"missed", "budget", "config"}
_FAILURES = {"access", "quota", "request", "contract"}
_OUTCOMES = _FAILURES | _UNAVAILABLE | _NOT_SENT | {"ok", "unknown"}
_SLOW = {"ttft_ms": "slow_ttft", "total_ms": "slow_total", "stream_tps": "slow_stream"}
_INCIDENTS = _FAILURES | {"unavailable", *_SLOW.values()}


def _outcome(row):
    value = row["outcome"]
    return value if value in _OUTCOMES else "unknown"


def _metric(row, name):
    try:
        value = row[name]
    except (KeyError, IndexError):
        return None
    if type(value) in (float, int) and math.isfinite(value) and value >= 0:
        return value
    return None


def _percentiles(values):
    """Median and nearest-rank tail percentiles. Keep small sample sizes visible."""
    n = len(values)
    if not n:
        return {"n": 0, "p50": None, "p95": None, "p99": None}
    values.sort()
    return {
        "n": n,
        "p50": median(values),
        "p95": values[math.ceil(95 * n / 100) - 1],
        "p99": values[math.ceil(99 * n / 100) - 1],
    }


def summary(rows):
    """Count complete outcomes, first-turn headers/TTFT and combined exchange time."""
    counts = Counter()
    metrics = {name: [] for name in _METRICS}
    for row in rows:
        outcome = _outcome(row)
        counts[outcome] += 1
        if outcome == "ok":
            for name in _METRICS:
                value = _metric(row, name)
                if value is not None:
                    metrics[name].append(value)
    passed = counts["ok"]
    executed = counts.total() - sum(counts[code] for code in _NOT_SENT)
    # Eligibility for this narrower indicator is independent of permission and validation errors.
    availability_n = passed + sum(counts[code] for code in _UNAVAILABLE)
    return {
        "samples": counts.total(),
        "executed": executed,
        "passed": passed,
        "success_pct": 100 * passed / executed if executed else None,
        "outcomes": dict(counts),
        "availability_n": availability_n,
        "availability_pct": 100 * passed / availability_n if availability_n else None,
        **{name: _percentiles(values) for name, values in metrics.items()},
    }


def _threshold(history, name, configured):
    values = [_metric(row, name) for row in history if _outcome(row) == "ok"]
    values = [value for value in values if value is not None]
    if len(values) < 8:
        return configured
    center = median(values)
    mad = median(abs(value - center) for value in values)
    if name == "stream_tps":
        floor = center - max(center / 2, 6 * mad)
        return max(configured or 0, floor) or None
    threshold = center + max(250, center, 6 * mad)
    return threshold if configured is None else min(configured, threshold)


def _signals(row, limits, previous):
    """Return all slow metrics so two slow totals still match if just one also has a slow start."""
    outcome = _outcome(row)
    if outcome in _UNAVAILABLE:
        return {"unavailable"}
    if outcome != "ok":
        return {outcome if outcome in _FAILURES else "unknown"}
    issues = set()
    missing = False
    for name, limit in limits.items():
        if limit is None:
            # A missing baseline cannot establish recovery after a latency alert.
            if previous == _SLOW[name]:
                missing = True
            continue
        value = _metric(row, name)
        if value is None:
            missing = True
        elif value < limit if name == "stream_tps" else value > limit:
            issues.add(_SLOW[name])
    return issues or {"unknown" if missing else "healthy"}


def thresholds(history, max_total_ms=None, max_ttft_ms=None, min_stream_tps=None):
    return {
        "total_ms": _threshold(history, "total_ms", max_total_ms),
        "ttft_ms": _threshold(history, "ttft_ms", max_ttft_ms),
        "stream_tps": _threshold(history, "stream_tps", min_stream_tps),
    }


def detect(rows, *, previous, max_total_ms=None, max_ttft_ms=None, min_stream_tps=None):
    """Confirm and clear incidents on consecutive slots, even across process restarts.

    During an incident the caller must keep the reference window anchored immediately
    before the first bad slot and append only the latest two slots to that window.
    Missing slots interrupt both confirmation and recovery.
    """
    if previous not in _INCIDENTS and previous != "healthy":
        previous = "unknown"
    rows = list(deque(rows, maxlen=HISTORY))
    limits = thresholds(rows[:-2], max_total_ms, max_ttft_ms, min_stream_tps)
    recent = [_signals(row, limits, previous) for row in rows[-2:]]
    if len(recent) == 2:
        common = recent[0] & recent[1]
        if common and "unknown" not in common:
            return next((code for code in _SLOW.values() if code in common), min(common))
    if previous in _INCIDENTS:
        return previous
    if not recent or "unknown" in recent[-1]:
        return "unknown"
    if "healthy" in recent[-1]:
        return "healthy"
    return previous
