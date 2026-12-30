"""Unit tests for Stage 2 Task 2 read-only UI data aggregation layer (`kya/ui_data.py`)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from kya import economy_report, monitor_store, service_store, ui_data, verdict


def _create_service_db(path: Path, *, mode: str = "adapter", targets: list[dict], jobs: list[dict]) -> Path:
    db = sqlite3.connect(path)
    with db:
        for sql in service_store.SCHEMA:
            db.execute(sql)
        settings = {
            "format": "kya.service/1",
            "monthly_budget_usd": "50.00",
            "monthly_calls": 10000,
            "grace_sec": 900,
            "targets": targets,
        }
        db.execute(
            "INSERT INTO service_meta VALUES (1, 2, ?, 3, ?, 1700000000, 1700003600)",
            (mode, service_store.encode(settings)),
        )
        for idx, job in enumerate(jobs, start=1):
            db.execute(
                """INSERT INTO service_jobs(
                    id, slot, revision, target, provider, model, api, kind, scheduled, expires,
                    created, started, deadline, finished, status, reason, planned_calls, usd,
                    calls, event, result, trend
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    job.get("id", idx),
                    job.get("slot", f"{job['target']}:{job['kind']}:{idx}"),
                    job.get("revision", 3),
                    job["target"],
                    job["provider"],
                    job["model"],
                    job["api"],
                    job["kind"],
                    job.get("scheduled", 1700000000 + idx * 60),
                    job.get("expires", 1700000900 + idx * 60),
                    job.get("created", 1700000000 + idx * 60),
                    job.get("started", 1700000010 + idx * 60),
                    job.get("deadline", 1700003610 + idx * 60),
                    job.get("finished", 1700000050 + idx * 60),
                    job.get("status", "PASS"),
                    job.get("reason"),
                    job.get("planned_calls", 10),
                    job.get("usd", "0.01"),
                    job.get("calls", 10),
                    json.dumps(job.get("event", {"kind": job["kind"], "target": job["target"]})),
                    json.dumps(job["result"]) if job.get("result") is not None else None,
                    json.dumps(job["trend"]) if job.get("trend") is not None else None,
                ),
            )
    db.close()
    return path


def _create_monitor_db(path: Path, *, targets: list[dict], samples: list[dict], economics: list[dict] = ()) -> Path:
    db = sqlite3.connect(path)
    with db:
        for sql in monitor_store._SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO kya_monitor VALUES ('send', 1)")
        economy_report.install(db, "send")
        for t in targets:
            db.execute(
                """INSERT INTO targets(
                    target, signature, model, api, scenario, interval, due, ended,
                    state, blocked, audit_state, audited
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    t["target"],
                    t.get("signature", f"sig-{t['target']}"),
                    t["model"],
                    t["api"],
                    t["scenario"],
                    t.get("interval", 300),
                    t.get("due", 1700004000),
                    t.get("ended", 1700003900),
                    t.get("state", "healthy"),
                    t.get("blocked", "ready"),
                    t.get("audit_state", "clear"),
                    1 if t.get("audited") else 0,
                ),
            )
        for idx, s in enumerate(samples, start=1):
            db.execute(
                """INSERT INTO samples(
                    id, target, at, outcome, http, reason, calls, reserve,
                    headers_ms, ttft_ms, total_ms, output_tokens, tps, stream_tps, skipped
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    s.get("id", idx),
                    s["target"],
                    s.get("at", 1700001000 + idx * 60),
                    s.get("outcome", "ok"),
                    s.get("http", 200),
                    s.get("reason"),
                    s.get("calls", 1),
                    s.get("reserve", 1000),
                    s.get("headers_ms", 120.0),
                    s.get("ttft_ms"),
                    s.get("total_ms"),
                    s.get("output_tokens"),
                    s.get("tps"),
                    s.get("stream_tps"),
                    s.get("skipped", 0),
                ),
            )
        for e in economics:
            db.execute(
                "INSERT INTO economics VALUES (?,?,?)",
                (e["sample"], e.get("signal", "clear"), json.dumps(e["payload"])),
            )
    db.close()
    return path


def _service_target(tid: str, provider: str, model: str, api: str = "chat") -> dict:
    return {
        "id": tid,
        "provider": provider,
        "model": model,
        "api": api,
        "enabled": True,
        "daily_hours": [0, 8, 16],
        "weekly_hour": 4,
        "weekday": 0,
        "daily_case": "text.sse",
        "cases": ["text.json", "text.sse", "tool.json", "tool.sse"],
        "daily_usd": "0.001",
        "api_usd": "0.01",
        "quality_usd": "0.01",
        "dubias_usd": "0.03",
    }


def test_canonical_model_and_openrouter_slug_resolution():
    assert ui_data.canonical_model("openai/gpt-5.4") == "gpt-5.4"
    assert ui_data.canonical_model("gpt-5.4") == "gpt-5.4"
    assert ui_data.canonical_model("anthropic/claude-sonnet-5-5") == "claude-sonnet-5-5"
    assert ui_data.canonical_model("custom-gpt", aliases={"custom-gpt": "gpt-5.4"}) == "gpt-5.4"

    assert ui_data.openrouter_slug("openai/gpt-5.4") == "openai/gpt-5.4"
    assert ui_data.openrouter_slug("gpt-5.4") == "openai/gpt-5.4"
    assert ui_data.openrouter_slug("claude-sonnet-4-6") == "anthropic/claude-sonnet-4.6"
    assert ui_data.openrouter_slug("anthropic/claude-sonnet-4-6") == "anthropic/claude-sonnet-4.6"
    assert ui_data.openrouter_slug("gemini-3.5-flash-lite") == "google/gemini-3.5-flash-lite"
    assert (
        ui_data.openrouter_slug("my-alias", overrides={"my-alias": "openai/gpt-5.4"})
        == "openai/gpt-5.4"
    )
    assert ui_data.openrouter_slug("totally-unknown-vendor-model") is None


def test_daily_job_never_overwrites_full_weekly_api_and_extracts_format_warnings_and_unscored_reason(tmp_path):
    svc_db = _create_service_db(
        tmp_path / "service.sqlite",
        targets=[_service_target("requesty-sonnet", "requesty", "anthropic/claude-sonnet-4-6", "messages")],
        jobs=[
            {
                "id": 1,
                "target": "requesty-sonnet",
                "provider": "requesty",
                "model": "anthropic/claude-sonnet-4-6",
                "api": "messages",
                "kind": "onboarding",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 18,
                    "status": "PASS",
                    "elapsed_ms": 4200.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS", "http": [200]},
                                {"scenario": "text.sse", "status": "PASS", "http": [200]},
                                {"scenario": "tool.json", "status": "PASS", "http": [200, 200]},
                                {"scenario": "tool.sse", "status": "PASS", "http": [200, 200]},
                            ],
                        },
                        {
                            "kind": "quality",
                            "status": "PASS",
                            "score": {
                                "version": 1,
                                "complete": True,
                                "graded": 8,
                                "correct": 8,
                                "missing": 0,
                                "format_warnings": {"beads": "format_warning", "pier": "format_warning"},
                                "tasks": {"beads": True},
                            },
                        },
                        {
                            "kind": "dubias",
                            "status": "INCOMPLETE",
                            "reason": "unscored",
                            "scored": 1,
                            "leader": None,
                            "series": [
                                {"http": [200, 200, 200], "decision": "scored", "leader": "claude-sonnet-4-6", "rank": 1},
                                {"http": [200, 200, 200], "decision": "partial", "unscored_reason": "truncated_max_tokens"},
                            ],
                        },
                    ],
                },
                # Trend intentionally omits format_warnings, matching real service_history.trend()
                "trend": {
                    "version": 1,
                    "status": "STABLE",
                    "state": "clear",
                    "signal": "clear",
                    "correct": 8,
                    "graded": 8,
                    "missed_stable": [],
                },
            },
            # Newer daily job with only text.sse must NOT erase the 4-scenario onboarding run
            {
                "id": 2,
                "target": "requesty-sonnet",
                "provider": "requesty",
                "model": "anthropic/claude-sonnet-4-6",
                "api": "messages",
                "kind": "daily",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 1,
                    "status": "PASS",
                    "elapsed_ms": 300.0,
                    "steps": [
                        {
                            "kind": "daily",
                            "status": "PASS",
                            "rows": [{"scenario": "text.sse", "status": "PASS", "http": [200]}],
                        }
                    ],
                },
            },
        ],
    )

    matrix = ui_data.build_matrix(service_db=svc_db, now=1700005000)
    assert matrix["summary"]["total"] == 1
    pair = matrix["pairs"][0]

    # Canonical model strips anthropic/ prefix
    assert pair["canonical_model"] == "claude-sonnet-4-6"
    assert pair["api_source"] == "onboarding"
    assert pair["latest_full_job"]["id"] == 1
    assert pair["latest_daily_job"]["id"] == 2
    assert set(pair["capabilities"]["supported"]) == {"text", "streaming", "tools"}

    # Quality stays OK on 8/8 while preserving format_warnings from the quality step score
    q_dim = pair["dimensions"]["quality"]
    assert q_dim["status"] == verdict.OK
    assert q_dim["details"]["format_warnings"] == {"beads": "format_warning", "pier": "format_warning"}

    # Dubias extracts unscored_reason from nested series entry
    id_dim = pair["dimensions"]["identity"]
    assert id_dim["status"] == verdict.INCONCLUSIVE
    assert id_dim["reason"] == "truncated_max_tokens"
    assert pair["overall"] == verdict.OK


def test_monitor_binding_via_monitor_json_and_all_7_dimensions_with_openrouter_and_overhead(tmp_path):
    svc_db = _create_service_db(
        tmp_path / "service.sqlite",
        targets=[
            _service_target("req-gpt", "requesty", "openai/gpt-5.4", "chat"),
            _service_target("rout-gpt", "routapi", "gpt-5.4", "chat"),
        ],
        jobs=[
            {
                "id": 1,
                "target": "req-gpt",
                "provider": "requesty",
                "model": "openai/gpt-5.4",
                "api": "chat",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 10,
                    "status": "PASS",
                    "elapsed_ms": 2000.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "text.sse", "status": "PASS"},
                                {"scenario": "tool.json", "status": "PASS"},
                                {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
                            ],
                        },
                        {"kind": "quality", "status": "PASS", "score": {"complete": True, "graded": 8, "correct": 8}},
                        {"kind": "dubias", "status": "PASS", "scored": 3, "ranking": "CLAIM_LEADS", "leader": "gpt-5.4", "series": []},
                    ],
                },
                "trend": {"status": "STABLE", "state": "clear", "signal": "clear", "correct": 8, "graded": 8, "missed_stable": []},
            },
            {
                "id": 2,
                "target": "rout-gpt",
                "provider": "routapi",
                "model": "gpt-5.4",
                "api": "chat",
                "kind": "weekly",
                "status": "FAIL",
                "result": {
                    "mode": "adapter",
                    "calls": 10,
                    "status": "FAIL",
                    "elapsed_ms": 5000.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "FAIL",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "text.sse", "status": "PASS"},
                                {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
                                {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
                            ],
                        },
                        {"kind": "quality", "status": "PASS", "score": {"complete": True, "graded": 8, "correct": 8}},
                        {"kind": "dubias", "status": "PASS", "scored": 3, "ranking": "CLAIM_LEADS", "leader": "gpt-5.4", "series": []},
                    ],
                },
                "trend": {"status": "STABLE", "state": "clear", "signal": "clear", "correct": 8, "graded": 8, "missed_stable": []},
            },
        ],
    )

    # Notice: monitor targets intentionally use arbitrary names (m-1..m-4) without provider prefix,
    # resolved via native monitor.json base_url/key_env!
    mon_db = _create_monitor_db(
        tmp_path / "monitor.sqlite",
        targets=[
            {"target": "m-uptime", "model": "gpt-5.4", "api": "chat", "scenario": "text.sse", "state": "healthy"},
            {"target": "m-speed", "model": "gpt-5.4", "api": "chat", "scenario": "speed.sse", "state": "healthy"},
            {"target": "m-cache", "model": "gpt-5.4", "api": "chat", "scenario": "cache.sse", "state": "healthy", "audited": True},
            {"target": "m-tokens", "model": "gpt-5.4", "api": "chat", "scenario": "tokens.sse", "state": "healthy", "audited": True},
        ],
        samples=[
            {"id": 1, "target": "m-uptime", "outcome": "ok", "ttft_ms": 400.0, "total_ms": 900.0},
            {"id": 2, "target": "m-speed", "outcome": "ok", "ttft_ms": 1800.0, "total_ms": 6000.0, "output_tokens": 120, "stream_tps": 3500.0},
            {"id": 3, "target": "m-speed", "outcome": "ok", "ttft_ms": 1900.0, "total_ms": 6100.0, "output_tokens": 120, "stream_tps": 3600.0},
            {"id": 4, "target": "m-speed", "outcome": "ok", "ttft_ms": 2000.0, "total_ms": 6200.0, "output_tokens": 120, "stream_tps": 3550.0},
            {"id": 5, "target": "m-cache", "outcome": "ok", "calls": 4},
            {"id": 6, "target": "m-tokens", "outcome": "ok", "calls": 3},
        ],
        economics=[
            {
                "sample": 5,
                "signal": "clear",
                "payload": {
                    "cache_status": "reuse",
                    "rows": [
                        {"stage": "first", "success": True, "usage_status": "ok", "input_tokens": 2085, "read_tokens": 0},
                        {"stage": "repeat_1", "success": True, "usage_status": "ok", "input_tokens": 2085, "read_tokens": 1920},
                        {"stage": "repeat_2", "success": True, "usage_status": "ok", "input_tokens": 2085, "read_tokens": 1920},
                        {"stage": "control", "success": True, "usage_status": "ok", "input_tokens": 2085, "read_tokens": 0},
                    ],
                },
            },
            {
                "sample": 6,
                "signal": "clear",
                "payload": {
                    "rows": [
                        {"stage": "short", "success": True, "usage_status": "ok", "input_tokens": 68, "output_tokens": 160},
                        {"stage": "medium", "success": True, "usage_status": "ok", "input_tokens": 581, "output_tokens": 160},
                        {"stage": "long", "success": True, "usage_status": "ok", "input_tokens": 2117, "output_tokens": 160},
                    ],
                    "counts": {
                        "kind": "tiktoken",
                        "local_inputs": [30, 543, 2079],
                        "local_output": 160,
                        "input_signal": "no_excess",
                        "output_signal": "no_excess",
                    },
                },
            },
        ],
    )

    monitor_config = {
        "targets": [
            {"id": tid, "base_url": "https://api.routapi.com/v1", "key_env": "ROUTAPI_KEY"}
            for tid in ("m-uptime", "m-speed", "m-cache", "m-tokens")
        ]
    }
    ui_config = {
        "providers": {
            "requesty": {"base_url": "https://router.requesty.ai/v1", "key_env": "REQUESTY_KEY", "reference": True},
            "routapi": {"base_url": "https://api.routapi.com/v1", "key_env": "ROUTAPI_KEY"},
        },
        "thresholds": {"max_base_overhead": 100, "or_degradation_pct": 70.0, "or_min_delta_ms": 500.0},
    }

    fake_or = lambda slug: (
        {"model": slug, "provider": "OpenAI", "or_ttft_p50_ms": 500.0, "or_throughput_p50": 100.0}
        if slug == "openai/gpt-5.4"
        else None
    )

    matrix = ui_data.build_matrix(
        service_db=svc_db,
        monitor_db=mon_db,
        monitor_config=monitor_config,
        ui_config=ui_config,
        openrouter_cache=fake_or,
        now=1700005000,
    )

    # Both providers align on canonical model "gpt-5.4"
    assert matrix["facets"]["models"] == ["gpt-5.4"]
    by_provider = {p["provider"]: p for p in matrix["pairs"]}
    rout = by_provider["routapi"]
    req = by_provider["requesty"]

    assert req["is_reference"] is True
    assert rout["coverage"] == {"checked": 7, "total": 7}
    assert rout["dimensions"]["uptime"]["status"] == verdict.OK
    assert rout["dimensions"]["cache"]["status"] == verdict.OK

    # Latency degraded vs OpenRouter (>70% and delta >= 500ms) -> WARNING + stream_tps marked reference_only
    lat = rout["dimensions"]["latency"]
    assert lat["status"] == verdict.WARNING
    assert lat["reason"] == "latency_degraded_vs_or"
    assert lat["details"]["notify"] is True
    assert lat["meta"]["stream_tps"]["reference_only"] is True
    assert lat["meta"]["thresholds"]["or_degradation_pct"] == 70.0

    # Tokens: +38 base overhead stays OK under default threshold 100, exact overhead exposed
    tok = rout["dimensions"]["tokens"]
    assert tok["status"] == verdict.OK
    assert tok["details"]["base_overhead"] == 38
    assert tok["meta"]["thresholds"]["max_base_overhead"] == 100

    # Overall is CRITICAL due to API tool.json failure
    assert rout["overall"] == verdict.CRITICAL

    # Compare capabilities distinguishes missing_vs_reference (tools) from both_unsupported (tool_choice_required)
    cmp_res = ui_data.compare_pairs(
        req["pair_id"],
        rout["pair_id"],
        service_db=svc_db,
        monitor_db=mon_db,
        monitor_config=monitor_config,
        ui_config=ui_config,
        now=1700005000,
    )
    assert cmp_res["warnings"] == []
    assert cmp_res["comparison"]["missing_vs_reference"] == {"tools": ["http_status"]}
    assert cmp_res["comparison"]["both_unsupported"] == {"tool_choice_required": ["http_status"]}
    assert set(cmp_res["comparison"]["both_supported"]) == {"text", "streaming"}


def test_matrix_filters_pair_detail_and_monitor_samples_and_missing_dbs(tmp_path):
    # Gracefully handles missing DB files
    empty = ui_data.build_matrix(service_db=tmp_path / "nope.sqlite", monitor_db=tmp_path / "nope2.sqlite")
    assert empty["pairs"] == []
    assert empty["service"]["available"] is False
    assert empty["monitor_available"] is False

    # Build a monitor-only DB linked via provider prefix ("linkmodel-...")
    mon_db = _create_monitor_db(
        tmp_path / "mon.sqlite",
        targets=[
            {"target": "linkmodel-tok", "model": "gpt-5.4", "api": "chat", "scenario": "tokens.sse", "state": "healthy", "audited": True},
        ],
        samples=[
            {"id": 1, "target": "linkmodel-tok", "outcome": "ok", "calls": 3, "ttft_ms": 500.0, "total_ms": 1500.0},
        ],
        economics=[
            {
                "sample": 1,
                "signal": "clear",
                "payload": {
                    "rows": [
                        {"stage": "short", "success": True, "usage_status": "ok", "input_tokens": 180, "usage_warning": None},
                        {"stage": "medium", "success": True, "usage_status": "ok", "input_tokens": 693},
                        {"stage": "long", "success": True, "usage_status": "ok", "input_tokens": 2229},
                    ],
                    "counts": {
                        "kind": "tiktoken",
                        "local_inputs": [30, 543, 2079],
                        "local_output": 160,
                        "input_signal": "no_excess",
                        "output_signal": "no_excess",
                    },
                },
            }
        ],
    )
    ui_config = {"providers": {"linkmodel": {"base_url": "https://api.linkmodel.ai/v1", "key_env": "LINKMODEL_KEY"}}}

    matrix = ui_data.build_matrix(monitor_db=mon_db, ui_config=ui_config)
    assert matrix["monitor_available"] is True
    assert len(matrix["pairs"]) == 1
    pair = matrix["pairs"][0]
    assert pair["provider"] == "linkmodel"
    # +150 overhead > 100 triggers WARNING(input_overhead)
    assert pair["dimensions"]["tokens"]["status"] == verdict.WARNING
    assert pair["dimensions"]["tokens"]["reason"] == "input_overhead"
    assert pair["dimensions"]["tokens"]["details"]["base_overhead"] == 150
    assert pair["overall"] == verdict.WARNING

    # Status filter works on all 4 traffic-light levels
    assert len(ui_data.build_matrix(monitor_db=mon_db, ui_config=ui_config, filters={"status": "WARNING"})["pairs"]) == 1
    assert len(ui_data.build_matrix(monitor_db=mon_db, ui_config=ui_config, filters={"status": "CRITICAL"})["pairs"]) == 0

    # Pair detail returns recent monitor samples
    detail = ui_data.get_pair_detail(pair["pair_id"], monitor_db=mon_db, ui_config=ui_config)
    assert detail is not None
    assert detail["pair"]["pair_id"] == pair["pair_id"]
    assert len(detail["recent_monitor_samples"]) == 1

    # Read-only monitor samples feed attributes provider properly
    feed = ui_data.read_monitor_samples(mon_db, ui_config=ui_config, provider="linkmodel", limit=10)
    assert feed["available"] is True
    assert len(feed["samples"]) == 1
    assert feed["samples"][0]["provider"] == "linkmodel"
    assert feed["samples"][0]["canonical_model"] == "gpt-5.4"
    assert feed["samples"][0]["economics_signal"] == "clear"


def test_mirror_zero_usage_gemini_5_of_7_and_simulation_mode(tmp_path):
    svc_db = _create_service_db(
        tmp_path / "sim_service.sqlite",
        mode="simulation",
        targets=[_service_target("comet-gem", "cometapi", "gemini-3.5-flash-lite", "gemini")],
        jobs=[
            {
                "id": 1,
                "target": "comet-gem",
                "provider": "cometapi",
                "model": "gemini-3.5-flash-lite",
                "api": "gemini",
                "kind": "onboarding",
                "status": "PASS",
                "result": {
                    "mode": "simulation",
                    "calls": 10,
                    "status": "PASS",
                    "elapsed_ms": 50.0,
                    "trust": {"status": "NOT_EVALUATED", "reason": "simulation"},
                    "steps": [
                        {"kind": "api", "status": "PASS", "rows": [{"scenario": "text.json", "status": "PASS"}]},
                        {"kind": "quality", "status": "PASS", "score": {"complete": True, "graded": 8, "correct": 8}},
                        {"kind": "dubias", "status": "PASS", "scored": 3, "series": [{"decision": "simulated"}]},
                    ],
                },
                "trend": {"status": "STABLE", "state": "clear", "signal": "clear", "correct": 8, "graded": 8, "missed_stable": []},
            }
        ],
    )
    mon_db = _create_monitor_db(
        tmp_path / "gem_mon.sqlite",
        targets=[
            {"target": "comet-gem-uptime", "model": "gemini-3.5-flash-lite", "api": "gemini", "scenario": "text.sse", "state": "healthy"},
            {"target": "comet-gem-cache", "model": "gemini-3.5-flash-lite", "api": "gemini", "scenario": "cache.sse", "state": "healthy", "audited": True},
        ],
        samples=[
            {"id": 1, "target": "comet-gem-uptime", "outcome": "ok", "ttft_ms": 200.0, "total_ms": 600.0},
            {"id": 2, "target": "comet-gem-cache", "outcome": "ok", "calls": 4},
        ],
        economics=[
            {
                "sample": 2,
                "signal": "unknown",
                "payload": {
                    "cache_status": "unknown",
                    "rows": [
                        {"stage": "first", "success": True, "usage_status": "ok", "input_tokens": 2000, "read_tokens": None, "write_tokens": None, "usage_warning": "mirror_zero_usage"}
                    ],
                },
            }
        ],
    )

    matrix = ui_data.build_matrix(service_db=svc_db, monitor_db=mon_db)
    assert matrix["service"]["mode"] == "simulation"
    pair = matrix["pairs"][0]
    assert pair["dimensions"]["api"]["status"] == verdict.OK
    assert pair["dimensions"]["quality"]["status"] == verdict.OK
    assert pair["dimensions"]["identity"]["status"] == verdict.INCONCLUSIVE
    assert pair["dimensions"]["cache"]["status"] == verdict.INCONCLUSIVE
    assert pair["dimensions"]["cache"]["reason"] == "no_cache_counter"
    assert pair["dimensions"]["tokens"]["status"] == verdict.WARNING
    assert pair["dimensions"]["tokens"]["reason"] == "mirror_zero_usage"
    assert pair["overall"] == verdict.WARNING


def test_explicit_monitor_binding_and_compare_warnings(tmp_path):
    svc_db = _create_service_db(
        tmp_path / "svc.sqlite",
        targets=[
            _service_target("ref-chat", "requesty", "openai/gpt-5.4", "chat"),
            _service_target("cand-resp", "routapi", "gpt-5.4", "responses"),
        ],
        jobs=[
            {
                "id": 1,
                "target": "ref-chat",
                "provider": "requesty",
                "model": "openai/gpt-5.4",
                "api": "chat",
                "kind": "daily",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 1,
                    "status": "PASS",
                    "elapsed_ms": 200.0,
                    "steps": [{"kind": "daily", "status": "PASS", "rows": [{"scenario": "text.sse", "status": "PASS"}]}],
                },
            },
            {
                "id": 2,
                "target": "cand-resp",
                "provider": "routapi",
                "model": "gpt-5.4",
                "api": "responses",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 2,
                    "status": "PASS",
                    "elapsed_ms": 400.0,
                    "steps": [
                        {"kind": "api", "status": "PASS", "rows": [{"scenario": "text.sse", "status": "PASS"}]},
                        {"kind": "quality", "status": "SKIPPED"},
                        {"kind": "dubias", "status": "NO_COVERAGE"},
                    ],
                },
            },
        ],
    )
    mon_db = _create_monitor_db(
        tmp_path / "mon.sqlite",
        targets=[{"target": "weird-probe-42", "model": "gpt-5.4", "api": "chat", "scenario": "text.sse", "state": "healthy"}],
        samples=[{"id": 1, "target": "weird-probe-42", "outcome": "ok"}],
    )
    ui_config = {"monitor_bindings": {"weird-probe-42": {"service_target": "ref-chat"}}}

    matrix = ui_data.build_matrix(service_db=svc_db, monitor_db=mon_db, ui_config=ui_config)
    by_tid = {p["service_target"]: p for p in matrix["pairs"]}
    assert by_tid["ref-chat"]["monitor_targets"] == ["weird-probe-42"]
    assert by_tid["ref-chat"]["api_source"] == "daily_only"

    cmp_res = ui_data.compare_pairs("ref-chat", "cand-resp", service_db=svc_db, monitor_db=mon_db, ui_config=ui_config)
    assert "different_api:chat_vs_responses" in cmp_res["warnings"]
    assert "daily_only_source" in cmp_res["warnings"]
    assert cmp_res["comparison"]["both_supported"] == ["streaming"]


def test_build_matrix_excludes_both_unsupported_for_candidates_against_reference(tmp_path):
    svc_db = _create_service_db(
        tmp_path / "svc_bu.sqlite",
        targets=[
            # Unknown future model (not in models.json) -> exercises reference both_unsupported fallback
            {"id": "req-s60", "provider": "requesty", "model": "anthropic/claude-sonnet-6-0", "api": "chat", "enabled": True},
            {"id": "clean-s60", "provider": "linkmodel", "model": "claude-sonnet-6-0", "api": "chat", "enabled": True},
            {"id": "rout-s60", "provider": "routapi", "model": "anthropic/claude-sonnet-6-0", "api": "chat", "enabled": True},
            # Known Claude 5.6 model -> catalog excluded_by_catalog keeps even reference OK
            {"id": "req-s56", "provider": "requesty", "model": "anthropic/claude-sonnet-5-6", "api": "chat", "enabled": True},
        ],
        jobs=[
            {
                "id": 1,
                "target": "req-s60",
                "provider": "requesty",
                "model": "anthropic/claude-sonnet-6-0",
                "api": "chat",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 5,
                    "status": "PASS",
                    "elapsed_ms": 500.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "auto.json", "status": "PASS"},
                                {"scenario": "dialogue.json", "status": "PASS"},
                                {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
                                {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
                            ],
                        },
                        {"kind": "quality", "status": "SKIPPED"},
                        {"kind": "dubias", "status": "NO_COVERAGE"},
                    ],
                },
            },
            {
                "id": 2,
                "target": "clean-s60",
                "provider": "linkmodel",
                "model": "claude-sonnet-6-0",
                "api": "chat",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 5,
                    "status": "PASS",
                    "elapsed_ms": 500.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "auto.json", "status": "PASS"},
                                {"scenario": "dialogue.json", "status": "PASS"},
                                {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
                                {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
                            ],
                        },
                        {"kind": "quality", "status": "SKIPPED"},
                        {"kind": "dubias", "status": "NO_COVERAGE"},
                    ],
                },
            },
            {
                "id": 3,
                "target": "rout-s60",
                "provider": "routapi",
                "model": "anthropic/claude-sonnet-6-0",
                "api": "chat",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 5,
                    "status": "PASS",
                    "elapsed_ms": 500.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "auto.json", "status": "PASS"},
                                {"scenario": "dialogue.json", "status": "FAIL", "reason": "invalid_dialogue_code"},
                                {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
                                {"scenario": "required.json", "status": "FAIL", "reason": "http_status"},
                            ],
                        },
                        {"kind": "quality", "status": "SKIPPED"},
                        {"kind": "dubias", "status": "NO_COVERAGE"},
                    ],
                },
            },
            {
                "id": 4,
                "target": "req-s56",
                "provider": "requesty",
                "model": "anthropic/claude-sonnet-5-6",
                "api": "chat",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 5,
                    "status": "PASS",
                    "elapsed_ms": 500.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "auto.json", "status": "PASS"},
                                {"scenario": "tool.json", "status": "FAIL", "reason": "http_status"},
                                {"scenario": "reasoning_off.sse", "status": "FAIL", "reason": "unexpected_reasoning"},
                            ],
                        },
                        {"kind": "quality", "status": "SKIPPED"},
                        {"kind": "dubias", "status": "NO_COVERAGE"},
                    ],
                },
            },
        ],
    )
    ui_config = {
        "providers": {
            "requesty": {"reference": True},
            "linkmodel": {"reference": False},
            "routapi": {"reference": False},
        }
    }

    matrix = ui_data.build_matrix(service_db=svc_db, ui_config=ui_config)
    by_key = {(p["provider"], p["canonical_model"]): p for p in matrix["pairs"]}

    # Clean candidate on unlisted model (same forced failures as reference) -> OK + both_unsupported noted
    lm60 = by_key[("linkmodel", "claude-sonnet-6-0")]
    assert lm60["overall"] == "OK"
    assert lm60["dimensions"]["api"]["status"] == "OK"
    assert lm60["dimensions"]["api"]["details"]["both_unsupported"] == ["tool.json", "required.json"]
    assert lm60["dimensions"]["api"]["meta"]["reference_provider"] == "requesty"

    # Broken candidate (also fails dialogue.json) -> CRITICAL with only dialogue.json in failed_scenarios
    rt60 = by_key[("routapi", "claude-sonnet-6-0")]
    assert rt60["overall"] == "CRITICAL"
    assert rt60["dimensions"]["api"]["reason"] == "invalid_dialogue_code"
    assert rt60["dimensions"]["api"]["details"]["failed_scenarios"] == ["dialogue.json"]
    assert rt60["dimensions"]["api"]["details"]["both_unsupported"] == ["tool.json", "required.json"]

    # Reference on known Claude 5.6 model -> catalog excluded_by_catalog keeps it OK
    rq56 = by_key[("requesty", "claude-sonnet-5-6")]
    assert rq56["overall"] == "OK"
    assert rq56["dimensions"]["api"]["status"] == "OK"
    assert rq56["dimensions"]["api"]["details"]["excluded_by_catalog"] == ["tool.json", "reasoning_off.sse"]


def test_build_matrix_small_output_excess_and_reference_token_fallback(tmp_path):
    svc_db = _create_service_db(
        tmp_path / "svc_tok.sqlite",
        targets=[
            {"id": "lm-luna", "provider": "linkmodel", "model": "gpt-5.6-luna", "api": "chat", "enabled": True},
            {"id": "req-s56", "provider": "requesty", "model": "anthropic/claude-sonnet-5-6", "api": "chat", "enabled": True},
            {"id": "lm-s56", "provider": "linkmodel", "model": "claude-sonnet-5-6", "api": "chat", "enabled": True},
            {"id": "rout-s56", "provider": "routapi", "model": "anthropic/claude-sonnet-5-6", "api": "chat", "enabled": True},
        ],
        jobs=[
            {
                "id": i + 1,
                "target": tid,
                "provider": prov,
                "model": mod,
                "api": "chat",
                "kind": "weekly",
                "status": "PASS",
                "result": {
                    "mode": "adapter",
                    "calls": 2,
                    "status": "PASS",
                    "elapsed_ms": 200.0,
                    "steps": [
                        {
                            "kind": "api",
                            "status": "PASS",
                            "rows": [
                                {"scenario": "text.json", "status": "PASS"},
                                {"scenario": "reject_limit.json", "status": "FAIL", "reason": "expected_rejection"},
                            ],
                        },
                        {"kind": "quality", "status": "SKIPPED"},
                        {"kind": "dubias", "status": "NO_COVERAGE"},
                    ],
                },
            }
            for i, (tid, prov, mod) in enumerate(
                [
                    ("lm-luna", "linkmodel", "gpt-5.6-luna"),
                    ("req-s56", "requesty", "anthropic/claude-sonnet-5-6"),
                    ("lm-s56", "linkmodel", "claude-sonnet-5-6"),
                    ("rout-s56", "routapi", "anthropic/claude-sonnet-5-6"),
                ]
            )
        ],
    )
    mon_db = _create_monitor_db(
        tmp_path / "mon_tok.sqlite",
        targets=[
            {"target": "lm-luna-tok", "model": "gpt-5.6-luna", "api": "chat", "scenario": "tokens.sse", "state": "healthy", "audited": True},
            {"target": "req-s56-spd", "model": "anthropic/claude-sonnet-5-6", "api": "chat", "scenario": "speed.sse", "state": "healthy", "audited": True},
            {"target": "lm-s56-spd", "model": "claude-sonnet-5-6", "api": "chat", "scenario": "speed.sse", "state": "healthy", "audited": True},
            {"target": "rout-s56-spd", "model": "anthropic/claude-sonnet-5-6", "api": "chat", "scenario": "speed.sse", "state": "healthy", "audited": True},
        ],
        samples=[
            {"id": 1, "target": "lm-luna-tok", "outcome": "ok"},
            {"id": 2, "target": "req-s56-spd", "outcome": "ok"},
            {"id": 3, "target": "lm-s56-spd", "outcome": "ok"},
            {"id": 4, "target": "rout-s56-spd", "outcome": "ok"},
        ],
        economics=[
            {
                "sample": 1,
                "signal": "usage_excess",
                "payload": {
                    "rows": [
                        {"stage": "short", "success": True, "usage_status": "ok", "input_tokens": 36, "output_tokens": 168, "reasoning_tokens": 0},
                        {"stage": "medium", "success": True, "usage_status": "ok", "input_tokens": 549, "output_tokens": 168, "reasoning_tokens": 0},
                        {"stage": "long", "success": True, "usage_status": "ok", "input_tokens": 2085, "output_tokens": 168, "reasoning_tokens": 0},
                    ],
                    "counts": {
                        "kind": "o200k_base",
                        "local_inputs": [30, 543, 2079],
                        "local_output": 159,
                        "input_signal": "no_excess",
                        "output_signal": "suspected_excess",
                        "input_steps": [],
                        "output_checks": [
                            {"stage": "short", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
                            {"stage": "medium", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
                            {"stage": "long", "reported": 168, "local": 159, "delta": 9, "tolerance": 8, "excess": True},
                        ],
                    },
                },
            },
            {
                "sample": 2,
                "signal": "clear",
                "payload": {
                    "rows": [
                        {"stage": "single", "success": True, "usage_status": "ok", "input_tokens": 40, "output_tokens": 160, "reasoning_tokens": 0},
                    ]
                },
            },
            {
                "sample": 3,
                "signal": "clear",
                "payload": {
                    "rows": [
                        {"stage": "single", "success": True, "usage_status": "ok", "input_tokens": 43, "output_tokens": 162, "reasoning_tokens": 0},
                    ]
                },
            },
            {
                "sample": 4,
                "signal": "clear",
                "payload": {
                    "rows": [
                        {"stage": "single", "success": True, "usage_status": "ok", "input_tokens": 40, "output_tokens": 260, "reasoning_tokens": 0},
                    ]
                },
            },
        ],
    )
    ui_config = {
        "providers": {
            "requesty": {"reference": True},
            "linkmodel": {"reference": False},
            "routapi": {"reference": False},
        }
    }
    mon_cfg = {
        "targets": [
            {"id": "lm-luna-tok", "base_url": "https://api.linkmodel.ai/v1", "api": "chat", "model": "gpt-5.6-luna"},
            {"id": "req-s56-spd", "base_url": "https://router.requesty.ai/v1", "api": "chat", "model": "anthropic/claude-sonnet-5-6"},
            {"id": "lm-s56-spd", "base_url": "https://api.linkmodel.ai/v1", "api": "chat", "model": "claude-sonnet-5-6"},
            {"id": "rout-s56-spd", "base_url": "https://api.routapi.com/v1", "api": "chat", "model": "anthropic/claude-sonnet-5-6"},
        ]
    }
    ui_config["providers"]["requesty"]["base_url"] = "https://router.requesty.ai/v1"
    ui_config["providers"]["linkmodel"]["base_url"] = "https://api.linkmodel.ai/v1"
    ui_config["providers"]["routapi"]["base_url"] = "https://api.routapi.com/v1"

    matrix = ui_data.build_matrix(service_db=svc_db, monitor_db=mon_db, monitor_config=mon_cfg, ui_config=ui_config)
    by_id = {(p["provider"], p["canonical_model"]): p for p in matrix["pairs"]}

    # 1. Clean reference with only reject_limit -> OK (not WARNING!)
    req_s56 = by_id[("requesty", "claude-sonnet-5-6")]
    assert req_s56["dimensions"]["api"]["status"] == "OK"
    assert req_s56["dimensions"]["api"]["details"]["soft_rejections"] == ["reject_limit:expected_rejection"]
    assert req_s56["dimensions"]["tokens"]["status"] == "INCONCLUSIVE"
    assert req_s56["dimensions"]["tokens"]["reason"] == "no_tokenizer"
    assert req_s56["overall"] == "OK"

    # 2. LinkModel gpt-5.6-luna (+9 output tokens) -> WARNING (small_output_excess), not CRITICAL
    lm_luna = by_id[("linkmodel", "gpt-5.6-luna")]
    assert lm_luna["dimensions"]["tokens"]["status"] == "WARNING"
    assert lm_luna["dimensions"]["tokens"]["reason"] == "small_output_excess"
    assert lm_luna["overall"] == "WARNING"

    # 3. LinkModel claude-sonnet-5-6 (no_tokenizer, matches Requesty) -> OK (ok_vs_reference)
    lm_s56 = by_id[("linkmodel", "claude-sonnet-5-6")]
    assert lm_s56["dimensions"]["tokens"]["status"] == "OK"
    assert lm_s56["dimensions"]["tokens"]["reason"] == "ok_vs_reference"
    assert lm_s56["overall"] == "OK"

    # 4. RoutAPI claude-sonnet-5-6 (no_tokenizer, +100 output tokens / +62.5% vs Requesty) -> CRITICAL
    rout_s56 = by_id[("routapi", "claude-sonnet-5-6")]
    assert rout_s56["dimensions"]["tokens"]["status"] == "CRITICAL"
    assert rout_s56["dimensions"]["tokens"]["reason"] == "suspected_excess_vs_reference"
    assert rout_s56["overall"] == "CRITICAL"


