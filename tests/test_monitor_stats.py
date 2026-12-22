import json
import sqlite3
from contextlib import closing

import pytest

from kya.monitor_stats import HISTORY, detect, summary


def sample(outcome="ok", *, total=800, ttft=300, headers=50, tps=10):
    return {"outcome": outcome, "headers_ms": headers, "ttft_ms": ttft, "total_ms": total, "tps": tps}


@pytest.mark.parametrize("outcomes", [[], ["budget", "missed", "config"]])
def test_absent_probes_do_not_claim_success_or_failure(outcomes):
    result = summary(sample(code) for code in outcomes)
    assert result["samples"] == len(outcomes)
    assert result["executed"] == result["availability_n"] == result["passed"] == 0
    assert result["success_pct"] is result["availability_pct"] is None
    for metric in ("ttft_ms", "headers_ms", "tps", "total_ms"):
        assert result[metric] == {"p50": None, "p95": None, "p99": None, "n": 0}


def test_sqlite_rows_and_attempt_denominators():
    rows = [sample(), sample(ttft=None, tps=None)]
    rows += [
        sample(code, total=99999)
        for code in (
            "timeout",
            "network",
            "upstream",
            "access",
            "quota",
            "request",
            "contract",
            "unknown",
            "config",
            "missed",
            "budget",
        )
    ]
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE samples(outcome, headers_ms, ttft_ms, total_ms, tps)")
        conn.executemany(
            "INSERT INTO samples VALUES(:outcome, :headers_ms, :ttft_ms, :total_ms, :tps)", rows
        )
        result = summary(conn.execute("SELECT * FROM samples ORDER BY rowid"))
        assert (
            detect(conn.execute("SELECT * FROM samples ORDER BY rowid LIMIT 2"), previous=None) == "healthy"
        )
    assert result["samples"] == 13
    assert result["executed"] == 10 and result["passed"] == 2 and result["success_pct"] == 20
    assert result["availability_n"] == 5 and result["availability_pct"] == 40
    assert result["outcomes"]["unknown"] == result["outcomes"]["contract"] == 1
    assert result["ttft_ms"]["n"] == result["tps"]["n"] == 1
    assert result["total_ms"]["p99"] == 800 and result["headers_ms"]["n"] == 2


def test_percentiles_omit_bad_or_missing_values_without_filling_zeros():
    rows = [sample(total=i, tps=0) for i in range(100, 0, -1)]
    rows += [sample(total=v) for v in (float("inf"), float("nan"), -1, True, "unknown", None)]
    result = summary(rows + [sample("untrusted-data")])
    assert result["total_ms"] == {"n": 100, "p50": 50.5, "p95": 95, "p99": 99}
    assert result["tps"]["p50"] == 0
    assert "untrusted-data" not in json.dumps(result, allow_nan=False)


def test_rare_failure_does_not_round_to_perfect_uptime():
    result = summary([sample()] * 25_000 + [sample("timeout")])
    assert 99.99 < result["success_pct"] == result["availability_pct"] < 100


@pytest.mark.parametrize("code", ["access", "quota", "request", "contract"])
def test_confirmation_and_recovery_require_consecutive_samples(code):
    bad = sample(code)
    assert detect([], previous=None) == "unknown"
    assert detect([bad], previous=None) == "unknown"
    assert detect([sample()], previous=None) == "healthy"
    assert detect([sample(), bad], previous="healthy") == "healthy"
    assert detect([bad] * 2, previous="healthy") == code
    assert detect([bad, sample()], previous=code) == code
    assert detect([sample()] * 2, previous=code) == "healthy"


def test_availability_groups_reachability_and_service_errors():
    rows = [sample("timeout"), sample("network"), sample("upstream")]
    assert detect(rows[:2], previous="healthy") == "unavailable"
    assert detect(rows, previous="unavailable") == "unavailable"
    assert detect(rows + [sample("quota")], previous="unavailable") == "unavailable"
    assert detect(rows + [sample("quota")] * 2, previous="unavailable") == "quota"


@pytest.mark.parametrize("code", ["missed", "config", "budget", "unknown"])
def test_gaps_break_streaks_and_do_not_end_incidents(code):
    gap = sample(code)
    bad = sample("quota")
    assert detect([bad, gap], previous="healthy") == "unknown"
    assert detect([bad, gap, bad], previous="unknown") == "unknown"
    assert detect([gap, gap], previous="quota") == "quota"
    assert detect([sample(), gap, sample()], previous="quota") == "quota"


def test_explicit_bounds_and_missing_evidence():
    limits = {"max_total_ms": 800, "max_ttft_ms": 300}
    both = sample(total=801, ttft=301)
    assert detect([sample()] * 2, previous=None, **limits) == "healthy"
    assert detect([both] * 2, previous=None, **limits) == "slow_ttft"
    assert detect([both, sample(total=801)], previous=None, **limits) == "slow_total"
    assert detect([sample(ttft=None)] * 2, previous="slow_ttft", **limits) == "slow_ttft"
    assert detect([sample(total=None)] * 2, previous="slow_total", **limits) == "slow_total"
    assert detect([sample(ttft=None)] * 2, previous="slow_ttft") == "slow_ttft"
    assert detect([sample()] * 2, previous="slow_ttft", **limits) == "healthy"


def test_relative_detection_excludes_the_current_pair_and_limits_history():
    good = sample(ttft=None)
    bad = sample(total=1800, ttft=None)
    assert detect([good] * 7 + [bad, bad], previous="healthy") == "healthy"
    assert detect([good] * 8 + [bad, bad], previous="healthy") == "slow_total"
    assert detect([good] * 8 + [bad, bad], previous="healthy", max_total_ms=2500) == "slow_total"
    rows = [bad] * 100 + [good] * (HISTORY - 2) + [bad, bad]
    assert detect(rows, previous="healthy") == "slow_total"
    assert detect(rows, previous="slow_total") == "slow_total"
    assert detect(rows[:-2] + [good, good], previous="slow_total") == "healthy"


def test_relative_bounds_resist_noise_and_ignore_failed_or_absent_metrics():
    tiny = [sample(ttft=40)] * 10
    assert detect(tiny + [sample(ttft=290)] * 2, previous="healthy") == "healthy"
    assert detect(tiny + [sample(ttft=291)] * 2, previous="healthy") == "slow_ttft"
    variable = [sample(total=500), sample(total=1500)] * 5
    assert detect(variable + [sample(total=2700)] * 2, previous="healthy") == "healthy"
    sparse = [sample("contract"), sample(ttft=None)] * 6
    assert detect(sparse + [sample(ttft=700)] * 2, previous="healthy") == "healthy"


def test_stream_slowdown_requires_two_rate_measurements():
    good = dict(sample(), stream_tps=100)
    bad = dict(sample(), stream_tps=39)
    assert detect([bad] * 2, previous=None, min_stream_tps=40) == "slow_stream"
    assert detect([good] * 8 + [bad, bad], previous="healthy") == "slow_stream"
    assert detect([good] * 8 + [sample()] * 2, previous="slow_stream") == "slow_stream"
    assert detect([good] * 8 + [bad, dict(bad, ttft_ms=2000)], previous="healthy") == "slow_stream"
    assert detect([good] * 10, previous="slow_stream") == "healthy"
