"""Strict, secret-free, single-scenario schedules. No environment or network access."""

import hashlib
import json
import re
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from . import baseline, catalog, contract, core, economy, extended, live
from .common import label


def check(ok):
    if not ok:
        raise ValueError("invalid monitor settings")


def integer(number, low, high):
    check(type(number) is int and low <= number <= high)
    return number


def micros(value):
    # Reject floats, exponents, sub-micro amounts and implicit rounding.
    check(isinstance(value, str) and re.fullmatch(r"(?:0|[1-9]\d{0,6})(?:\.\d{1,6})?", value, re.ASCII))
    return integer(int(Decimal(value) * 1_000_000), 1, 10**13 - 1)


def usd(value):
    return f"{value // 1_000_000}.{value % 1_000_000:06d}"


@dataclass(frozen=True)
class Probe:
    target: core.Target
    case: core.Scenario
    endpoint: live.Endpoint
    reserve: int
    interval: int
    timeout: int
    tokens: int
    include_usage: bool
    max_total_ms: int | None
    max_ttft_ms: int | None
    min_stream_tps: int | None
    signature: str
    audit: economy.Audit | None = None

    @property
    def name(self):
        return self.target.name

    @property
    def pauses(self):
        return (self.case.calls - 1) * self.audit.gap if self.audit else 0


@dataclass(frozen=True)
class Schedule:
    probes: tuple[Probe, ...]
    budget: int
    calls: int

    def plan(self):
        rows = []
        total = 0
        for p in self.probes:
            calls = ((86400 + p.interval - 1) // p.interval) * p.case.calls
            total += p.reserve * calls
            rows.append(
                {
                    "target": p.name,
                    "api": p.target.api,
                    "model": p.target.model,
                    "case": p.case.name,
                    "interval_sec": p.interval,
                    "max_tokens": p.tokens,
                    **(
                        {"prefix_words": p.audit.words, "gap_sec": p.audit.gap}
                        if p.case.name == "cache.json"
                        else {}
                    ),
                    **(
                        {"counter": p.audit.counter_kind, "counts": p.audit.counts}
                        if p.case.name == "tokens.json"
                        else {}
                    ),
                    "max_calls_per_day": calls,
                    "reserve_per_day_usd": usd(p.reserve * calls),
                }
            )
        return {
            "mode": "plan",
            "targets": rows,
            "daily_budget_usd": usd(self.budget),
            "daily_calls": self.calls,
            "planned_calls": sum(r["max_calls_per_day"] for r in rows),
            "planned_reserve_usd": usd(total),
            "would_exceed_budget": total > self.budget
            or sum(r["max_calls_per_day"] for r in rows) > self.calls,
        }


_FIELDS = {
    "id",
    "api",
    "model",
    "case",
    "interval_sec",
    "timeout_sec",
    "max_tokens",
    "matrix",
    "base_url",
    "key_env",
    "auth",
    "provider_model",
    "stream_profile",
    "include_usage",
    "reserve_usd_per_call",
    "max_total_ms",
    "max_ttft_ms",
    "min_stream_tps",
}


SPEED_TEXT = " ".join(str(i) for i in range(1, 81))


def _speed(api, model, send):
    task = "Write the integers from 1 through 80 in ascending order, separated by spaces. No other text."
    reply = contract.decode(api, send(contract.text_request(api, model, task)), tool=False)
    text = contract.final_text(api, reply)
    contract.require(text.split() == SPEED_TEXT.split(), "incorrect_value")


def _probe(row, cases, matrix, directory, counters):
    check(
        isinstance(row, dict) and row.keys() <= (_FIELDS | economy.FIELDS) and baseline.valid_tag(row["id"])
    )
    api = row["api"]
    check(api in live.DEFAULTS)
    target = core.Target(row["id"], api, row["model"], row.get("stream_profile", "strict"))
    custom = "base_url" in row
    if not custom:
        check(not row.keys() & {"auth", "provider_model"})
    check(row.get("auth", "native") in ("native", "bearer"))
    if "provider_model" in row:
        label(row["provider_model"])
    options = SimpleNamespace(
        api=api,
        model=target.model,
        base_url=row.get("base_url"),
        gateway_model=row.get("provider_model"),
        gateway_auth=row.get("auth", "native"),
    )
    endpoint = live._endpoint(options, custom)
    if custom or "key_env" in row:
        key_env = row["key_env"]
        check(isinstance(key_env, str) and re.fullmatch(r"KYA_MONITOR_KEY_[A-Z0-9_]{1,48}", key_env))
        endpoint = replace(endpoint, env=key_env)
    speed = row.get("case") == "speed.sse"
    series = row.get("case") in ("tokens.json", "cache.json")
    audit = economy.configure(row, directory, counters)
    name = "text.json" if series else row.get("case", "text.sse")
    case = cases["text.sse" if speed else name]
    use_matrix = row.get("matrix", False)
    check(type(use_matrix) is bool)
    rule = None
    if use_matrix:
        _, selected = matrix.allocation(target, (case,))
        check(case.name in selected)
        case = selected[case.name]
        rule = next(e.document() for e in matrix.entries if e.id == target.model and e.api == api)
    if speed:
        case = core.Scenario("speed.sse", 1, _speed, stream=True)
    if series:
        case = economy.scenario(row["case"], audit)
    include_usage = row.get("include_usage", False)
    check(type(include_usage) is bool and (not include_usage or (case.stream and api == "chat")))
    check("max_ttft_ms" not in row or case.stream)
    if "min_stream_tps" in row:
        check(speed)
        integer(row["min_stream_tps"], 1, 1_000_000)
    for field in ("max_ttft_ms", "max_total_ms"):
        if field in row:
            integer(row[field], 1, 3_600_000)
    tokens = live.FIXED.get(case.name.partition(".")[0])
    if tokens is None:
        tokens = integer(row.get("max_tokens", 256), 1, 8192)
    else:
        check("max_tokens" not in row)
    # Store only a digest of route/config. Never persist URLs, key names or key values.
    settings = dict(row, reserve_usd_per_call=micros(row["reserve_usd_per_call"]))
    if audit and audit.counts:
        check(tokens >= audit.counts[-1])
    if audit and audit.counter_digest:
        settings["tokenizer"] = audit.counter_digest
    signature = hashlib.sha256(
        json.dumps([baseline.CONTRACT, settings, rule], sort_keys=True).encode()
    ).hexdigest()
    return Probe(
        target,
        case,
        endpoint,
        micros(row["reserve_usd_per_call"]),
        integer(row["interval_sec"], 5, 86400),
        integer(row.get("timeout_sec", 60), 1, 300),
        tokens,
        include_usage,
        row.get("max_total_ms"),
        row.get("max_ttft_ms"),
        row.get("min_stream_tps"),
        signature,
        audit,
    )


def parse(doc, *, directory=Path(".")):
    check(isinstance(doc, dict) and doc.keys() == {"daily_budget_usd", "daily_calls", "targets"})
    check(isinstance(doc["targets"], list) and 1 <= len(doc["targets"]) <= 1000)
    cases = {s.name: s for s in extended.profile("extended")}
    matrix = catalog.load_catalog()
    counters = {}
    probes = tuple(_probe(row, cases, matrix, directory, counters) for row in doc["targets"])
    check(len({p.name for p in probes}) == len(probes))
    schedule = Schedule(probes, micros(doc["daily_budget_usd"]), integer(doc["daily_calls"], 1, 10**7))
    hosts = {}
    for p in probes:
        ep = p.endpoint
        origin = (ep.host, ep.port or 443)
        check(hosts.setdefault(ep.env, origin) == origin)
        check(p.case.calls <= schedule.calls and p.reserve * p.case.calls <= schedule.budget)
    return schedule
