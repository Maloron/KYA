"""Two slices of the same offline ledger, including a compressed gap across the boundary."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import monitor, monitor_stats, window
from kya.__main__ import main

ROOT = Path(__file__).resolve().parents[1]


def points(ok, errors=0, failure="network", ms=300, rate=60):
    return monitor_stats.summary(
        [{"outcome": "ok", "total_ms": ms, "stream_tps": rate}] * ok + [{"outcome": failure}] * errors
    )


@pytest.mark.parametrize(
    "after,flags",
    [
        (points(0), []),
        (points(1, 18), []),
        (points(19, 1), []),
        (points(10, 10), ["availability_drop"]),
        (points(10, 10, "quota"), ["success_drop"]),
        (points(22, ms=600, rate=30), []),
        (points(22, ms=601, rate=29), ["total_ms_rise", "stream_tps_drop"]),
    ],
)
def test_review_signals_and_insufficient_windows(after, flags):
    result = window.compare(points(24), after)
    assert result["review"] == flags
    if not after["executed"]:
        assert set(result["delta"].values()) == {None}


def test_intermittent_tail_uses_successes_only():
    rows = [{"outcome": "ok", "ttft_ms": 50 if i % 5 else 1600} for i in range(20)]
    rows.append({"outcome": "timeout", "ttft_ms": 9e8})
    before = monitor_stats.summary([rows[1]] * 20)
    result = window.compare(before, monitor_stats.summary(rows))
    assert result["review"] == ["ttft_ms_rise"]
    assert result["delta"]["ttft_ms_p95"] == 1550


def test_price_comparison_with_different_volume_and_missing_prices():
    old = {"attempts": 2, "priced": 2, "unconfirmed_runs": 0, "expected_usd": "0.000000000000000000000002"}
    new = dict(old, attempts=4, priced=4, expected_usd="0.000000000000000000000005")
    assert window._price(old, new) == 25
    assert window._price(old, dict(new, priced=3)) is None
    assert window._price(dict(old, unconfirmed_runs=1), new) is None
    assert window._price(dict(old, expected_usd="0"), new) is None
    large = dict(old, expected_usd="1030792150079999998969207.8504")
    assert window._price(large, large) == 0


def test_cache_unknown_limits_comparison():
    old = {
        "read_unknown": 0,
        "missing_usage": 0,
        "invalid_usage": 0,
        "hit_rate_pct": 95,
        "read_share_pct": 20,
    }
    new = dict(old, hit_rate_pct=85, read_share_pct=28)
    assert window._cache(old, new) == {"hit_rate_pp": -10, "read_share_pp": 8}
    for field in ("read_unknown", "missing_usage", "invalid_usage"):
        assert window._cache(dict(old, **{field: 1}), new) is None


def test_real_journal_cut_and_gap(tmp_path, capsys, monkeypatch):
    cfg = ROOT / "monitor.example.json"
    db = tmp_path / "compare.sqlite"
    now = 432000
    monkeypatch.setattr(monitor, "time", SimpleNamespace(time=lambda: now))
    for delta in (0, 6900):
        now += delta
        assert main(["monitor", "--simulate", "--config", str(cfg), "--db", str(db)]) == 0
    capsys.readouterr()
    snapshot = db.read_bytes()
    assert main(["history", "--db", str(db), "--compare", "--target", "sample-chat", "--hours", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["previous_window"] == {"since": now - 7199, "at": now - 3600}
    assert result["since"] == now - 3599
    (current,) = result["targets"]
    previous = current["comparison"]["previous"]
    for period in (current, previous):
        assert period["samples"] == 12
        assert period["outcomes"] == {"ok": 1, "missed": 11}
    assert "state" not in previous and "pending" not in previous
    assert db.read_bytes() == snapshot


@pytest.mark.parametrize("filename", ["economy", "quality"])
def test_audits_without_cross_window_leak(tmp_path, capsys, monkeypatch, filename):
    cfg = ROOT / f"{filename}.example.json"
    db = tmp_path / "audit.db"
    now = 432000
    monkeypatch.setattr(monitor, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    for _ in range(2):
        now += 7200
        assert main(["monitor", "--simulate", "--config", str(cfg), "--db", str(db)]) == 0
    capsys.readouterr()
    assert main(["history", "--db", str(db), "--compare", "--hours", "2"]) == 0
    rows = json.loads(capsys.readouterr().out)["targets"]
    comparison = rows[0]["comparison"]
    old, changes = comparison["previous"], comparison["delta"]
    assert "latest" not in json.dumps(old) and "state" not in json.dumps(old)
    if filename == "quality":
        assert changes["accuracy_pp"] == 0 and old["quality"]["graded"] == 8
        assert "reference" not in old["quality"]
    else:
        assert old["economics"]["warm"]["valid_usage"] == 2
        assert changes["warm"] == {"hit_rate_pp": 0, "read_share_pp": 0}
        assert changes["expected_usd_per_call_pct"] == 0
        assert rows[1]["comparison"]["previous"]["economics"]["priced"] == 3
        for field in ("passed", "unconfirmed_runs"):
            partial = dict(rows[0], economics=rows[0]["economics"].copy())
            if field == "passed":
                partial[field] = 0
            else:
                partial["economics"][field] = 1
            delta = window.compare(rows[0], partial)["delta"]
            assert delta["economics_gap"] == "incomplete_series"
            assert delta["cache"] is delta["warm"] is delta["expected_usd_per_call_pct"] is None
