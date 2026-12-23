"""Passive request-level monitoring. No transport, raw messages, persistence or live probes."""

import hashlib
import json
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

from . import baseline, contract, meter, monitor_stats
from .common import label, parse_json
from .monitor_config import check, integer

MAX_ROWS = 100_000
_MAX_TIME = 2**40
_FIELDS = {"target", "at", "outcome", "total_ms", "ttft_ms", "usage"}
_LIMITS = {
    "max_failure_pct",
    "max_unavailable_pct",
    "max_p95_total_ms",
    "max_p95_ttft_ms",
    "min_hit_rate_pct",
    "min_read_share_pct",
    "max_missing_usage_pct",
}
_OUTCOMES = monitor_stats._OUTCOMES - monitor_stats._NOT_SENT | {"cancelled"}


def register(sub):
    p = sub.add_parser(
        "observe", allow_abbrev=False, help="Сводки по локальному потоку обезличенных метрик"
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--resume", type=Path, help="Одна последняя сводка из предыдущего запуска")
    p.add_argument("--input", type=Path, required=True, help="Путь к JSONL или - для стандартного ввода")


def _settings(doc):
    check(doc.keys() == {"format", "window_sec", "min_samples", "targets"})
    check(doc["format"] == "kya.observe/1")
    size = integer(doc["window_sec"], 1, 86400)
    minimum = integer(doc["min_samples"], 1, MAX_ROWS)
    check(isinstance(doc["targets"], list) and 1 <= len(doc["targets"]) <= 100)
    specs = {}
    for spec in doc["targets"]:
        check(spec.keys() - _LIMITS == {"id", "api", "model", "scenario"})
        check(spec["api"] in contract.APIS and baseline.valid_tag(spec["scenario"]))
        check(baseline.valid_tag(spec["id"]) and spec["id"] not in specs)
        label(spec["model"])
        check(spec.keys() & _LIMITS)
        for key in spec.keys() & _LIMITS:
            integer(spec[key], 0, 100 if key.endswith("_pct") else 86400000)
        specs[spec["id"]] = spec
    return size, minimum, specs


def _usage(data):
    if data is None:
        return {"usage_status": "missing"}
    check(
        {"input_tokens", "output_tokens"}
        <= data.keys()
        <= {"input_tokens", "output_tokens", "read_tokens", "write_tokens"}
    )
    for key, n in data.items():
        integer(n, int(key == "input_tokens"), 2**31 - 1)
    check(data.get("read_tokens", 0) + data.get("write_tokens", 0) <= data["input_tokens"])
    return {
        "usage_status": "ok",
        "input_tokens": data["input_tokens"],
        "read_tokens": data.get("read_tokens"),
        "write_tokens": data.get("write_tokens"),
    }


def _row(doc):
    check(doc.keys() <= _FIELDS and doc["outcome"] in _OUTCOMES)
    for field in ("ttft_ms", "total_ms"):
        if field in doc:
            integer(doc[field], 0, 86400000)
    if "ttft_ms" in doc and "total_ms" in doc:
        check(doc["ttft_ms"] <= doc["total_ms"])
    if "usage" in doc:
        check(doc["outcome"] == "ok" and isinstance(doc["usage"], dict))
    return {
        "outcome": doc["outcome"],
        "total_ms": doc.get("total_ms"),
        "ttft_ms": doc.get("ttft_ms"),
        "usage": _usage(doc.get("usage")),
    }


def _measurements(stats, minimum):
    unknown = stats["outcomes"].get("unknown", 0)

    def rate(denominator):
        if denominator < minimum:
            return None, None
        # Even if every unknown request had succeeded, a confirmed outage may be visible.
        failures = denominator - stats["passed"]
        if unknown:
            return None, 100 * failures / (denominator + unknown)
        return 100 * failures / denominator, None

    def tail(metric):
        item = stats[metric]
        # Missing timings may hide slow replies. Do not clear an alert on a partial sample.
        available = not unknown and item["n"] == stats["passed"] >= minimum
        return (item["p95"] if available else None), None

    cache = stats["cache"]
    enough = cache["successful"] >= minimum and not unknown
    reads = enough and cache["read_known"] == cache["successful"]
    return {
        "min_hit_rate_pct": (cache["hit_rate_pct"] if reads else None, None),
        "min_read_share_pct": (cache["read_share_pct"] if reads else None, None),
        "max_missing_usage_pct": (
            100 * cache["missing_usage"] / cache["successful"] if enough else None,
            None,
        ),
        "max_failure_pct": rate(stats["executed"] - unknown),
        "max_unavailable_pct": rate(stats["availability_n"]),
        "max_p95_total_ms": tail("total_ms"),
        "max_p95_ttft_ms": tail("ttft_ms"),
    }


def _verdict(spec, rows, minimum, previous):
    stats = monitor_stats.summary(r for r in rows if r["outcome"] != "cancelled")
    stats["cancelled"] = len(rows) - stats["samples"]
    stats["cache"] = meter.cache_summary(r["usage"] for r in rows if r["outcome"] == "ok")
    metrics = _measurements(stats, minimum)
    checks = {}
    for name in sorted(spec.keys() & _LIMITS):
        value, lower = metrics[name]
        bad = None
        if value is not None:
            bad = value < spec[name] if name.startswith("min_") else value > spec[name]
        if lower is not None and lower > spec[name]:
            bad = True
        prior, active = previous.get(name, (None, False))
        event = None
        if bad is not None and prior == bad and bad != active:
            active = bad
            event = "opened" if active else "recovered"
        previous[name] = bad, active
        checks[name] = {
            "value": value,
            "lower_bound_pct": lower,
            "limit": spec[name],
            "breach": bad,
            "active": active,
            "event": event,
        }
    return {
        "target": spec["id"],
        "api": spec["api"],
        "model": spec["model"],
        "scenario": spec["scenario"],
        "observed": len(rows),
        "stats": stats,
        "checks": checks,
    }


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _restore(last, config_id, size, specs, states):
    """Catch accidental edits and discontinuities. Only resume a trusted local snapshot."""
    check(last["format"] == "kya.observation/1" and last["config_id"] == config_id)
    check(last["checksum"] == _digest({k: v for k, v in last.items() if k != "checksum"}))
    start = integer(last["start"], 0, _MAX_TIME)
    end = integer(last["until"], 1, _MAX_TIME)
    check(start + integer(last["windows"], 1, _MAX_TIME) * size == end)
    for item, spec in zip(last["targets"], specs.values(), strict=True):
        check(item["target"] == spec["id"] and item["checks"].keys() == spec.keys() & _LIMITS)
        for key, result in item["checks"].items():
            active, bad = result["active"], result["breach"]
            check(type(active) is bool and (bad is None or type(bad) is bool))
            states[spec["id"]][key] = bad, active
    return end


def windows(doc, stream, *, resume=None):
    """Emit closed windows. The caller asserts coverage with start and exclusive until markers."""
    size, minimum, specs = _settings(doc)
    rows = defaultdict(list)
    states = defaultdict(dict)
    config_id = _digest(doc)
    expected = _restore(resume, config_id, size, specs, states) if resume is not None else None
    start = floor = None
    emitted = False
    count = 0

    def emit(length):
        result = {
            "format": "kya.observation/1",
            "config_id": config_id,
            "start": start,
            "until": start + length * size,
            "windows": length,
            "targets": [_verdict(spec, rows[key], minimum, states[key]) for key, spec in specs.items()],
        }
        result["checksum"] = _digest(result)
        return result

    while line := stream.readline(4097):
        check(len(line) <= 4096)
        record = parse_json(line.decode("utf-8"))
        if start is None:
            check(record.keys() == {"start"})
            start = floor = integer(record["start"], 0, _MAX_TIME)
            check(expected is None or start == expected)
            continue
        marker = record.keys() == {"until"}
        at = integer(record["until" if marker else "at"], floor, _MAX_TIME)
        if not marker:
            key = record["target"]
            check(key in specs)
            row = _row(record)
        floor = at
        if at >= start + size:
            yield emit(1)
            emitted = True
            rows.clear()
            count = 0
            start += size
            # A large clock jump must not generate an unbounded sequence of empty reports.
            empty = (at - start) // size
            if empty:
                yield emit(empty)
                start += empty * size
        if not marker:
            check(count < MAX_ROWS)
            rows[key].append(row)
            count += 1
    # EOF cannot testify to a complete interval.
    check(emitted and floor == start and not count)


def main(args, load):
    try:
        config = load(args.config)
        resume = load(args.resume) if args.resume is not None else None
        check(args.resume is None or isinstance(resume, dict))
        source = nullcontext(sys.stdin.buffer) if str(args.input) == "-" else args.input.open("rb")
        with source as stream:
            for result in windows(config, stream, resume=resume):
                print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        print(
            "Проверьте конфигурацию, поля метрик, порядок времени и закрытие окна. См. OBSERVE.md.",
            file=sys.stderr,
        )
        return 2
