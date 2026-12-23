"""An external application exports only normalized, final request metrics."""

import io
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import observe
from kya.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "observe.example.json"
INPUT = ROOT / "observe.example.ndjson"
ARGS = ["observe", "--config", str(CONFIG), "--input"]
ID = "sample-chat"
LATENCY = "max_p95_ttft_ms"
OK = {"target": ID, "outcome": "ok", "at": 0, "total_ms": 600, "ttft_ms": 300}
BAD = dict(OK, ttft_ms=501)


def settings():
    return json.loads(CONFIG.read_bytes())


def feed(*rows, doc=None):
    raw = "\n".join(map(json.dumps, rows))
    return list(observe.windows(doc or settings(), io.BytesIO(raw.encode())))


def test_cli_and_stream_identical_no_raw_fields(monkeypatch, capsys):
    assert main([*ARGS, str(INPUT)]) == 0
    file_result = capsys.readouterr().out
    monkeypatch.setattr(observe.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(INPUT.read_bytes())))
    assert main([*ARGS, "-"]) == 0
    assert capsys.readouterr().out == file_result
    results = [json.loads(line)["targets"][0] for line in file_result.splitlines()]
    assert len(results) == 5
    checks = [row["checks"][LATENCY] for row in results]
    assert [r["event"] for r in checks] == [None, None, "opened", None, "recovered"]
    assert [r["active"] for r in checks] == [False, False, True, True, False]
    assert [r["value"] for r in checks] == [250, 1200, 1200, 250, 250]
    for row in results:
        cache = row["stats"]["cache"]
        assert (cache["hits"], cache["valid_usage"], cache["hit_rate_pct"]) == (1, 2, 50)
        assert (cache["read_tokens"], cache["input_tokens"], cache["read_share_pct"]) == (800, 2000, 40)
        assert cache["write_unknown"] == 2


@pytest.mark.parametrize("cut", [1, 2, 3, 4])
def test_restart_is_identical_at_every_boundary(tmp_path, capsys, cut):
    uninterrupted = list(observe.windows(settings(), io.BytesIO(INPUT.read_bytes())))
    position = tmp_path / "last.json"
    position.write_text(json.dumps(uninterrupted[cut - 1]))
    rest = tmp_path / "continuation"
    rest.write_bytes(
        json.dumps({"start": cut * 60}).encode()
        + b"\n"
        + b"\n".join(INPUT.read_bytes().splitlines()[1 + 3 * cut :])
    )
    assert main([*ARGS, str(rest), "--resume", str(position)]) == 0
    assert [json.loads(r) for r in capsys.readouterr().out.splitlines()] == uninterrupted[cut:]


def test_failed_resume_never_falls_back_to_new_session():
    last = feed({"start": 0}, BAD, BAD, {"until": 60})[0]
    changed = settings()
    changed["min_samples"] = 1
    data = b'{"start":60}\n{"until":120}'
    for doc, first in [
        (changed, data),
        (settings(), data.replace(b"60", b"61")),
        (settings(), data.replace(b"60", b"59")),
    ]:
        with pytest.raises(ValueError):
            list(observe.windows(doc, io.BytesIO(first), resume=last))
    last["targets"][0]["checks"][LATENCY]["active"] = True
    with pytest.raises(ValueError):
        list(observe.windows(settings(), io.BytesIO(data), resume=last))


@pytest.mark.parametrize("model", ["C:/temp/file", "file:/example", "vendor/../test"])
def test_paths_are_not_public_names(model):
    doc = settings()
    doc["targets"][0]["model"] = model
    with pytest.raises(ValueError):
        feed({"start": 0}, {"until": 60}, doc=doc)


def test_reports_without_waiting_for_eof():
    rows = observe.windows(settings(), io.BytesIO(b'{"start":0}\n{"until":60}\nbroken'))
    assert next(rows)["until"] == 60
    with pytest.raises(ValueError):
        next(rows)


def test_boundaries_minimums_and_large_skips():
    a, b, c = feed({"start": 0}, BAD, dict(BAD, at=60), {"until": 60000000})
    assert a["targets"][0]["observed"] == b["targets"][0]["observed"] == 1
    assert c["windows"] == 999998 and c["start"] == 120 and c["until"] == 60000000
    for part in (a, b, c):
        assert part["targets"][0]["checks"][LATENCY]["breach"] is None


def test_no_gap_or_missing_time_can_clear_a_failure_or_confirm_it():
    doc = settings()
    doc["min_samples"] = 1
    for seq in product(("slow", "ok", "empty", "missing"), repeat=5):
        rows = [{"start": 0}]
        expected = []
        active = False
        last = None
        for i, kind in enumerate(seq):
            if kind != "empty":
                row = dict(BAD if kind == "slow" else OK, at=i * 60)
                if kind == "missing":
                    del row["ttft_ms"]
                rows.append(row)
            rows.append({"until": (i + 1) * 60})
            if kind == last and kind in ("slow", "ok"):
                active = kind == "slow"
            expected.append(active)
            last = kind
        got = [r["targets"][0]["checks"][LATENCY]["active"] for r in feed(*rows, doc=doc)]
        assert got == expected, seq


def test_disjoint_targets_and_denominators():
    doc = settings()
    doc["targets"].append(dict(doc["targets"][0], id="second"))
    (window,) = feed(
        {"start": 0},
        OK,
        dict(OK, outcome="quota"),
        dict(OK, outcome="stream"),
        dict(OK, outcome="cancelled"),
        dict(OK, target="second"),
        dict(OK, target="second"),
        {"until": 60},
        doc=doc,
    )
    a, b = window["targets"]
    assert a["observed"] == 4 and a["stats"]["executed"] == 3 and a["stats"]["cancelled"] == 1
    assert a["stats"]["availability_n"] == 2
    assert a["checks"]["max_failure_pct"]["value"] == pytest.approx(200 / 3)
    assert a["checks"]["max_unavailable_pct"]["value"] == 50
    assert a["checks"][LATENCY]["breach"] is None
    assert all(r["breach"] is False for r in b["checks"].values())


def test_unknown_does_not_confirm_or_clear_rates():
    (part,) = feed({"start": 0}, OK, OK, dict(OK, outcome="unknown"), {"until": 60})
    checks = part["targets"][0]["checks"]
    assert checks["max_unavailable_pct"]["breach"] is checks["max_failure_pct"]["breach"] is None


def test_unknown_does_not_hide_a_proven_outage_or_clear_slow_alert():
    rows = [{"start": 0}]
    for i, batch in enumerate(
        (
            [BAD] * 2,
            [BAD] * 2,
            [OK] * 2 + [dict(OK, outcome="unknown")] * 98,
            [OK] * 2 + [dict(OK, outcome="unknown")] * 98,
            [dict(OK, outcome="timeout")] * 99 + [dict(OK, outcome="unknown")],
            [dict(OK, outcome="timeout")] * 99 + [dict(OK, outcome="unknown")],
        )
    ):
        rows.extend(dict(r, at=60 * i) for r in batch)
    results = feed(*rows, {"until": 360})
    for result in results[1:]:
        assert result["targets"][0]["checks"][LATENCY]["active"]
    for code in ("max_failure_pct", "max_unavailable_pct"):
        item = results[-1]["targets"][0]["checks"][code]
        assert item["event"] == "opened" and item["lower_bound_pct"] == 99 and item["value"] is None


def test_unknown_cache_neither_confirms_nor_clears_an_incident():
    doc = settings()
    doc["targets"][0].update(min_hit_rate_pct=70, min_read_share_pct=40, max_missing_usage_pct=10)
    rows = [{"start": 0}]
    for i, count in enumerate([20, 20, None, None, 90, 90]):
        row = dict(OK, at=i * 60)
        if count is not None:
            row["usage"] = {"input_tokens": 100, "output_tokens": 5, "read_tokens": count}
        rows.extend([row, row, {"until": (i + 1) * 60}])
    checks = [r["targets"][0]["checks"] for r in feed(*rows, doc=doc)]
    assert [r["min_read_share_pct"]["active"] for r in checks] == [False, True, True, True, True, False]
    assert not any(r["min_hit_rate_pct"]["active"] for r in checks)
    assert checks[2]["min_read_share_pct"]["breach"] is None
    assert checks[3]["max_missing_usage_pct"]["event"] == "opened"
    assert checks[5]["max_missing_usage_pct"]["event"] == "recovered"


def test_usage_missing_reads_writes_and_lower_bound():
    one = dict(OK, usage={"input_tokens": 100, "output_tokens": 10, "read_tokens": 80, "write_tokens": 10})
    two = dict(OK, usage={"input_tokens": 300, "output_tokens": 0})
    (part,) = feed({"start": 0}, one, two, OK, {"until": 60})
    cache = part["targets"][0]["stats"]["cache"]
    assert cache["successful"] == 3 and cache["missing_usage"] == 1 and cache["valid_usage"] == 2
    assert cache["hit_rate_pct"] == 50 and cache["read_share_pct"] == 20
    assert cache["lower_bound"] and cache["write_unknown"] == 1 and cache["write_tokens"] == 10


@pytest.mark.parametrize(
    "bad",
    [
        dict(OK, prompt="private"),
        dict(OK, target="private"),
        dict(OK, at=0.1),
        dict(OK, outcome="private"),
        dict(OK, total_ms=-1),
        dict(OK, ttft_ms=601),
        dict(OK, total_ms=False),
        dict(OK, usage={"output_tokens": 2, "input_tokens": 0}),
        dict(OK, usage={"input_tokens": 10, "output_tokens": 2, "read_tokens": 10, "write_tokens": 1}),
        dict(OK, usage={"input_tokens": 10, "output_tokens": 2, "private": True}),
        dict(OK, outcome="network", usage={"input_tokens": 10, "output_tokens": 2}),
        {"until": -1},
        {"until": True},
        {"until": 60, "extra": "private"},
    ],
)
def test_bad_row_cannot_leak(tmp_path, capsys, bad):
    path = tmp_path / "input"
    path.write_text('{"start":0}\n' + json.dumps(bad) + '\n{"until":60}\n')
    assert main([*ARGS, str(path)]) == 2
    out, err = capsys.readouterr()
    assert not out and "private" not in err


@pytest.mark.parametrize(
    "raw",
    [
        b'{"start":0,"start":5}\n',
        b'{"until":60}',
        b'{"start":0}\n{"until":59}',
        b"\xff",
        b'{"start":10}\n{"until":20}\n{"until":19}',
        b" " * 4096 + b'{"start":0}',
    ],
)
def test_invalid_frames(raw):
    with pytest.raises(ValueError):
        list(observe.windows(settings(), io.BytesIO(raw)))


def test_row_cap_is_global_per_window(monkeypatch):
    with pytest.raises(ValueError):
        feed({"start": 0})
    with pytest.raises(ValueError):
        feed({"start": 0}, {"until": 0})
    monkeypatch.setattr(observe, "MAX_ROWS", 2)
    with pytest.raises(ValueError):
        feed({"start": 0}, OK, OK, OK, {"until": 60})
    assert len(feed({"start": 0}, OK, OK, dict(OK, at=60), {"until": 120})) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"max_failure_pct": True},
        {"id": "not allowed"},
        {"scenario": "private/url"},
        {"api": "other"},
        {"price": 1},
    ],
)
def test_strict_configuration(bad):
    doc = settings()
    doc["targets"][0].update(bad)
    with pytest.raises(ValueError):
        feed({"start": 0}, {"until": 60}, doc=doc)
