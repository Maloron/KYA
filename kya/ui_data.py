"""Read-only aggregation layer for the local KYA web UI.

Combines `service.sqlite` (API compatibility, Quality, Model identity / Dubias),
read-only `monitor.sqlite` (Uptime, Latency, Cache, Token usage), optional
OpenRouter latency benchmarks, and `verdict.py` into a unified 7-direction view.
Never writes to either SQLite database or alters existing KYA contracts.
"""

from __future__ import annotations

import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from . import catalog, extended, meter, monitor_stats, openrouter_latency, verdict
from .common import parse_json
from .monitor_store import connect

_KNOWN_VENDOR_PREFIXES = (
    "openai/",
    "anthropic/",
    "google/",
    "meta-llama/",
    "deepseek/",
    "x-ai/",
    "mistralai/",
    "qwen/",
)

_MODEL_VENDOR_RULES = (
    (re.compile(r"^(?:gpt-|chatgpt-|o[134](?:$|[-.]))", re.I), "openai"),
    (re.compile(r"^claude-", re.I), "anthropic"),
    (re.compile(r"^gemini-", re.I), "google"),
    (re.compile(r"^deepseek-", re.I), "deepseek"),
    (re.compile(r"^grok-", re.I), "x-ai"),
    (re.compile(r"^qwen", re.I), "qwen"),
    (re.compile(r"^(?:mistral-|codestral-|pixtral-)", re.I), "mistralai"),
    (re.compile(r"^llama-", re.I), "meta-llama"),
)

_OR_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+$")
_UPTIME_NOT_SENT = {"missed", "budget", "config"}
_SLOW_STATES = {"slow_ttft", "slow_total", "slow_stream"}
_CACHE_SCENARIOS = {"cache.json", "cache.sse"}
_TOKEN_SCENARIOS = {"tokens.json", "tokens.sse"}
_UPTIME_PREFERRED_SCENARIOS = ("text.sse", "text.json")
_LATENCY_PREFERRED_SCENARIOS = ("speed.sse", "text.sse")
_REF_TOKEN_SCENARIO_PRIORITY = (
    "speed.sse",
    "tokens.sse",
    "tokens.json",
    "cache.sse",
    "cache.json",
    "usage.json",
    "text.sse",
    "text.json",
)


def _extract_reported_tokens_by_scenario(
    m_targets: list[dict],
    monitor_cfg_by_id: dict[str, dict],
) -> dict[tuple[str, int | None], dict]:
    """Extract comparable reported token counts per `(scenario, prefix_words)` for reference fallback."""
    out: dict[tuple[str, int | None], dict] = {}
    for t in m_targets:
        econ = t.get("latest_economics")
        if not econ:
            continue
        payload = econ.get("payload") or {}
        rows = [
            r
            for r in (payload.get("rows") or [])
            if isinstance(r, dict) and r.get("success") and r.get("usage_status") == "ok"
        ]
        if not rows:
            continue
        scen = t.get("scenario") or ""
        cfg_row = monitor_cfg_by_id.get(t["target"]) or {}
        prefix_words = cfg_row.get("prefix_words") if scen in _CACHE_SCENARIOS else None
        if scen in _TOKEN_SCENARIOS:
            picked = next((r for r in rows if r.get("stage") == "long"), None) or next(
                (r for r in rows if r.get("stage") == "short"), rows[0]
            )
        elif scen in _CACHE_SCENARIOS:
            picked = next((r for r in rows if r.get("stage") == "first"), rows[0])
        else:
            picked = next((r for r in rows if r.get("stage") == "single"), rows[0])

        inp = picked.get("input_tokens")
        inp_val = inp if type(inp) is int and inp > 0 else None
        out_raw = picked.get("output_tokens")
        hidden = picked.get("reasoning_tokens")
        out_val = (
            out_raw - hidden
            if type(out_raw) is int and type(hidden) is int and out_raw >= hidden
            else None
        )
        if inp_val is None and out_val is None:
            continue
        key = (scen, prefix_words)
        at = econ.get("at") or 0
        prev = out.get(key)
        if prev is None or at >= prev["at"]:
            out[key] = {
                "scenario": scen,
                "stage": picked.get("stage"),
                "prefix_words": prefix_words,
                "input_tokens": inp_val,
                "output_tokens": out_val,
                "at": at,
            }
    return out


def _match_reference_tokens(
    cand_map: dict[tuple[str, int | None], dict],
    ref_map: dict[tuple[str, int | None], dict],
    ref_provider: str,
) -> dict | None:
    """Find the highest-priority shared scenario between candidate and reference for token comparison."""
    shared = set(cand_map) & set(ref_map)
    if not shared:
        return None

    def _rank(k: tuple[str, int | None]) -> tuple[int, str, int]:
        scen, pw = k
        prio = _REF_TOKEN_SCENARIO_PRIORITY.index(scen) if scen in _REF_TOKEN_SCENARIO_PRIORITY else 99
        return (prio, scen, pw or 0)

    for key in sorted(shared, key=_rank):
        c_row = cand_map[key]
        r_row = ref_map[key]
        has_in = c_row["input_tokens"] is not None and r_row["input_tokens"] is not None
        has_out = c_row["output_tokens"] is not None and r_row["output_tokens"] is not None
        if has_in or has_out:
            return {
                "scenario": c_row["scenario"],
                "stage": c_row["stage"],
                "reference_provider": ref_provider,
                "cand_input": c_row["input_tokens"] if has_in else None,
                "ref_input": r_row["input_tokens"] if has_in else None,
                "cand_output": c_row["output_tokens"] if has_out else None,
                "ref_output": r_row["output_tokens"] if has_out else None,
            }
    return None


_BUNDLED_CATALOG = None
_EXTENDED_BY_NAME = None


def _catalog_excluded_scenarios(canon: str, raw_model: str, api: str) -> set[str]:
    """Return builtin scenarios marked `excluded/*` in bundled `models.json` for `(model, api)`."""
    global _BUNDLED_CATALOG, _EXTENDED_BY_NAME
    if _BUNDLED_CATALOG is None:
        _BUNDLED_CATALOG = catalog.load_catalog()
    if _EXTENDED_BY_NAME is None:
        _EXTENDED_BY_NAME = {c.name: c for c in extended.profile("extended")}
    rule = next((row for row in _BUNDLED_CATALOG.entries if row.id == canon and row.api == api), None)
    if rule is None and raw_model and raw_model != canon:
        rule = next((row for row in _BUNDLED_CATALOG.entries if row.id == raw_model and row.api == api), None)
    if rule is None:
        return set()
    gw = api == "chat"
    return {
        name
        for name, case in _EXTENDED_BY_NAME.items()
        if (rule.skip_reason(case, gateway_chat=gw) or "").startswith("excluded/")
    }


def default_thresholds() -> dict:
    return {
        "or_degradation_pct": verdict.DEFAULT_OR_DEGRADATION_PCT,
        "or_min_delta_ms": verdict.DEFAULT_OR_MIN_DELTA_MS,
        "or_min_samples": verdict.DEFAULT_OR_MIN_SAMPLES,
        "or_window": 5,
        "max_base_overhead": verdict.DEFAULT_MAX_BASE_OVERHEAD,
    }


def resolve_thresholds(ui_config: dict | None = None) -> dict:
    base = default_thresholds()
    raw = (ui_config or {}).get("thresholds") or {}
    if isinstance(raw, dict):
        for key in ("or_degradation_pct", "or_min_delta_ms"):
            val = raw.get(key)
            if type(val) in (int, float) and val >= 0:
                base[key] = float(val)
        for key in ("or_min_samples", "or_window", "max_base_overhead"):
            val = raw.get(key)
            if type(val) is int and val >= 0:
                base[key] = val
    return base


def canonical_model(model: str | None, *, aliases: dict[str, str] | None = None) -> str:
    """Normalize provider-specific model IDs so Requesty and gateways align on one matrix row."""
    if not model:
        return ""
    raw = str(model).strip()
    if aliases and raw in aliases:
        return str(aliases[raw]).strip()
    lower = raw.lower()
    for prefix in _KNOWN_VENDOR_PREFIXES:
        if lower.startswith(prefix):
            stripped = raw[len(prefix) :]
            if aliases and stripped in aliases:
                return str(aliases[stripped]).strip()
            return stripped
    return raw


_CLAUDE_DASH_VER_RE = re.compile(r"^(claude-[a-z]+-)(\d+)-(\d+)$", re.I)


def _normalize_or_model_part(model_part: str) -> str:
    """OpenRouter names Claude point releases with a dot (claude-sonnet-4.6 vs 4-6)."""
    m = _CLAUDE_DASH_VER_RE.match(model_part)
    if m:
        return f"{m.group(1)}{m.group(2)}.{m.group(3)}"
    return model_part


def openrouter_slug(
    model: str | None,
    *,
    canonical: str | None = None,
    overrides: dict[str, str] | None = None,
) -> str | None:
    """Resolve an OpenRouter `author/slug` identifier for latency benchmarking."""
    raw = str(model or "").strip()
    canon = canonical if canonical is not None else canonical_model(raw)
    if overrides:
        for key in (raw, canon):
            if key and key in overrides:
                val = overrides[key]
                return val if isinstance(val, str) and _OR_SLUG_RE.fullmatch(val) else None
    if raw and _OR_SLUG_RE.fullmatch(raw):
        vendor, _, rest = raw.partition("/")
        return f"{vendor}/{_normalize_or_model_part(rest)}"
    if canon and _OR_SLUG_RE.fullmatch(canon):
        vendor, _, rest = canon.partition("/")
        return f"{vendor}/{_normalize_or_model_part(rest)}"
    if canon:
        norm_canon = _normalize_or_model_part(canon)
        for pattern, vendor in _MODEL_VENDOR_RULES:
            if pattern.match(norm_canon):
                candidate = f"{vendor}/{norm_canon}"
                if _OR_SLUG_RE.fullmatch(candidate):
                    return candidate
    return None


def _normalize_url(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    parts = urlsplit(url.strip())
    if not parts.hostname:
        return None
    port = parts.port
    default_port = 443 if parts.scheme == "https" else 80 if parts.scheme == "http" else None
    host = parts.hostname.lower().rstrip(".")
    netloc = f"{host}:{port}" if port and port != default_port else host
    path = parts.path.rstrip("/")
    return f"{netloc}{path}"


def _open_readonly(path: Path | str | None):
    if not path:
        return None
    resolved = Path(path)
    if not resolved.is_file() or resolved.stat().st_size == 0:
        return None
    db = connect(resolved, read_only=True)
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def _table_exists(db: sqlite3.Connection, name: str) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}


def _read_service_state(service_db: Path | str | None) -> dict:
    empty = {
        "available": False,
        "mode": None,
        "revision": 0,
        "enabled": False,
        "last_tick": None,
        "configured_targets": {},
        "full_jobs": {},
        "daily_jobs": {},
        "all_target_meta": {},
    }
    db = _open_readonly(service_db)
    if db is None:
        return empty
    with closing(db):
        if not _table_exists(db, "service_meta") or not _table_exists(db, "service_jobs"):
            return empty
        db.execute("BEGIN")
        meta = db.execute("SELECT * FROM service_meta WHERE singleton=1").fetchone()
        if not meta:
            return empty
        settings = parse_json(meta["settings"]) if meta["settings"] else None
        configured = {}
        all_meta = {}
        if settings and isinstance(settings.get("targets"), list):
            for row in settings["targets"]:
                tid = row["id"]
                info = {
                    "target": tid,
                    "provider": row["provider"],
                    "model": row["model"],
                    "api": row["api"],
                    "enabled": bool(row.get("enabled", True)),
                    "configured": True,
                }
                configured[tid] = info
                all_meta[tid] = info

        full_jobs = {}
        daily_jobs = {}
        rows = db.execute(
            """SELECT id, revision, target, provider, model, api, kind, status, reason,
                      scheduled, started, finished, planned_calls, calls, usd, event, result, trend
               FROM service_jobs
               ORDER BY id DESC"""
        ).fetchall()
        for row in rows:
            tid = row["target"]
            if tid not in all_meta:
                all_meta[tid] = {
                    "target": tid,
                    "provider": row["provider"],
                    "model": row["model"],
                    "api": row["api"],
                    "enabled": False,
                    "configured": False,
                }
            if row["status"] not in ("PASS", "FAIL", "INCOMPLETE") or not row["result"]:
                continue
            if row["kind"] in ("weekly", "onboarding") and tid not in full_jobs:
                full_jobs[tid] = dict(row)
            elif row["kind"] == "daily" and tid not in daily_jobs:
                daily_jobs[tid] = dict(row)

        return {
            "available": True,
            "mode": meta["mode"],
            "revision": meta["revision"],
            "enabled": meta["active_since"] is not None,
            "last_tick": meta["last_tick"],
            "configured_targets": configured,
            "full_jobs": full_jobs,
            "daily_jobs": daily_jobs,
            "all_target_meta": all_meta,
        }


def _extract_service_signals(full_job: dict | None, daily_job: dict | None) -> dict:
    """Extract API rows, Quality (with format_warnings), Dubias (with unscored_reason), and Trust."""
    out = {
        "api_rows": None,
        "api_source": None,
        "capabilities": None,
        "quality_input": None,
        "quality_detail": None,
        "identity_input": None,
        "dubias_detail": None,
        "trust": None,
        "latest_full_job": None,
        "latest_daily_job": None,
        "service_freshness_at": None,
        "daily_uptime_fallback": None,
    }

    if daily_job:
        daily_res = parse_json(daily_job["result"])
        out["latest_daily_job"] = {
            "id": daily_job["id"],
            "status": daily_job["status"],
            "reason": daily_job["reason"],
            "finished": daily_job["finished"],
            "calls": daily_job["calls"],
            "elapsed_ms": daily_res.get("elapsed_ms"),
        }
        if daily_job["finished"]:
            out["service_freshness_at"] = daily_job["finished"]
        if daily_job["status"] == "PASS":
            out["daily_uptime_fallback"] = {"state": "healthy"}
        elif daily_job["status"] == "FAIL":
            out["daily_uptime_fallback"] = {"state": "contract"}
        elif daily_job["reason"] in ("access", "quota", "unavailable"):
            out["daily_uptime_fallback"] = {"state": daily_job["reason"]}

    if not full_job:
        if daily_job:
            daily_res = parse_json(daily_job["result"])
            step = next((s for s in daily_res.get("steps", []) if s.get("kind") == "daily"), None)
            if step and step.get("rows"):
                out["api_rows"] = step["rows"]
                out["api_source"] = "daily_only"
                out["capabilities"] = verdict.summarize_capabilities(step["rows"])
        return out

    result = parse_json(full_job["result"])
    trend = parse_json(full_job["trend"]) if full_job["trend"] else None
    if isinstance(trend, dict):
        trend.pop("_binding", None)
    trust_report = result.get("trust")
    if isinstance(trust_report, dict) and trust_report.get("status") == "NOT_EVALUATED":
        # Simulation mode marks trust as NOT_EVALUATED; do not let it override step signals.
        trust_for_verdict = None
    else:
        trust_for_verdict = trust_report if isinstance(trust_report, dict) else None

    out["trust"] = trust_for_verdict
    out["latest_full_job"] = {
        "id": full_job["id"],
        "kind": full_job["kind"],
        "status": full_job["status"],
        "reason": full_job["reason"],
        "finished": full_job["finished"],
        "calls": full_job["calls"],
        "elapsed_ms": result.get("elapsed_ms"),
        "verdict": trust_report.get("status") if isinstance(trust_report, dict) else None,
        "checks": {s["kind"]: s["status"] for s in result.get("steps", []) if "kind" in s},
    }
    if full_job["finished"]:
        out["service_freshness_at"] = max(out["service_freshness_at"] or 0, full_job["finished"])

    steps = {s.get("kind"): s for s in result.get("steps", []) if isinstance(s, dict)}

    api_step = steps.get("api")
    if api_step and api_step.get("rows"):
        out["api_rows"] = api_step["rows"]
        out["api_source"] = full_job["kind"]
        out["capabilities"] = verdict.summarize_capabilities(api_step["rows"])

    # Quality: pull format_warnings from the quality step score even when trend/trust drops it.
    q_step = steps.get("quality")
    q_score = q_step.get("score") if isinstance(q_step, dict) and isinstance(q_step.get("score"), dict) else None
    format_warnings = dict(q_score.get("format_warnings") or {}) if q_score else {}

    q_source = None
    if isinstance(trust_for_verdict, dict) and isinstance(trust_for_verdict.get("quality"), dict):
        q_source = dict(trust_for_verdict["quality"])
    elif isinstance(trend, dict):
        q_source = dict(trend)
    elif q_score is not None:
        q_source = dict(q_score)

    if q_source is not None:
        if format_warnings and "format_warnings" not in q_source:
            q_source["format_warnings"] = format_warnings
        out["quality_input"] = q_source
        out["quality_detail"] = {
            "score": q_score,
            "trend": trend,
            "format_warnings": format_warnings,
            "step_status": q_step.get("status") if q_step else None,
        }

    # Model identity / Dubias: pull unscored_reason from series items as well as trust.fingerprint.
    fp_step = steps.get("dubias")
    series = list(fp_step.get("series") or []) if isinstance(fp_step, dict) else []
    unscored_reasons = [s["unscored_reason"] for s in series if isinstance(s, dict) and s.get("unscored_reason")]
    first_unscored = unscored_reasons[0] if unscored_reasons else None

    fp_trust = (
        dict(trust_for_verdict["fingerprint"])
        if isinstance(trust_for_verdict, dict) and isinstance(trust_for_verdict.get("fingerprint"), dict)
        else None
    )
    if fp_trust is not None:
        if first_unscored and not fp_trust.get("unscored_reason"):
            fp_trust["unscored_reason"] = first_unscored
        out["identity_input"] = fp_trust
    elif isinstance(fp_step, dict):
        step_status = fp_step.get("status")
        if step_status == "NO_COVERAGE":
            id_input = {"status": "NO_COVERAGE", "scored": 0, "runs": 0}
        elif first_unscored:
            id_input = {
                "decision": "partial",
                "unscored_reason": first_unscored,
                "scored": fp_step.get("scored", 0),
                "runs": len(series),
            }
        elif fp_step.get("ranking"):
            id_input = {
                "ranking": fp_step["ranking"],
                "scored": fp_step.get("scored", 0),
                "runs": len(series),
                "alternatives": {fp_step["leader"]: fp_step.get("scored", 0)}
                if fp_step.get("leader") and fp_step["ranking"] == "RECHECK_IDENTITY"
                else {},
            }
        elif step_status == "INCOMPLETE":
            id_input = {
                "status": "partial",
                "unscored_reason": fp_step.get("reason") or "incomplete_dubias",
                "scored": fp_step.get("scored", 0),
                "runs": len(series),
            }
        elif step_status == "PASS" and series and all(s.get("decision") == "simulated" for s in series):
            id_input = {"status": "NOT_EVALUATED", "scored": fp_step.get("scored", 0), "runs": len(series)}
        else:
            id_input = None
        out["identity_input"] = id_input

    if isinstance(fp_step, dict):
        out["dubias_detail"] = {
            "status": fp_step.get("status"),
            "reason": fp_step.get("reason"),
            "scored": fp_step.get("scored", 0),
            "runs": len(series),
            "leader": fp_step.get("leader"),
            "ranking": fp_step.get("ranking"),
            "unscored_reason": first_unscored,
            "series": series,
        }

    return out


def _index_monitor_config(monitor_config: dict | None) -> dict[str, dict]:
    if not isinstance(monitor_config, dict):
        return {}
    targets = monitor_config.get("targets")
    if not isinstance(targets, list):
        return {}
    out = {}
    for row in targets:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            out[row["id"]] = row
    return out


def _match_provider_for_monitor_target(
    target_row: dict,
    *,
    monitor_cfg_by_id: dict[str, dict],
    providers_cfg: dict[str, dict],
    monitor_bindings: dict[str, dict | str],
    service_targets: dict[str, dict],
) -> tuple[str, str | None, str | None]:
    """Return (provider, linked_service_target, canonical_override) using the agreed 3-step ladder."""
    tid = target_row["target"]

    # Step 0: Explicit binding in ui_config.
    if tid in monitor_bindings:
        binding = monitor_bindings[tid]
        if isinstance(binding, str):
            return binding, None, None
        if isinstance(binding, dict):
            svc_tid = binding.get("service_target")
            prov = binding.get("provider")
            if not prov and svc_tid and svc_tid in service_targets:
                prov = service_targets[svc_tid]["provider"]
            if prov:
                return prov, svc_tid, binding.get("canonical_model")

    # Step 1: Native monitor.json config (exact match on base_url or key_env).
    mcfg = monitor_cfg_by_id.get(tid)
    if mcfg and providers_cfg:
        m_url = _normalize_url(mcfg.get("base_url"))
        m_env = mcfg.get("key_env")
        for pname, pinfo in providers_cfg.items():
            if not isinstance(pinfo, dict):
                continue
            p_env = pinfo.get("key_env")
            p_urls = [_normalize_url(pinfo.get("base_url"))]
            for extra in (pinfo.get("extra_base_urls") or ()):
                p_urls.append(_normalize_url(extra))
            if (m_env and p_env and m_env == p_env) or (m_url and m_url in p_urls):
                return pname, None, None

    # Step 2: Match by exact service target ID or prefix of service target ID / known provider.
    if tid in service_targets:
        return service_targets[tid]["provider"], tid, None

    for svc_tid in sorted(service_targets, key=len, reverse=True):
        if tid.startswith(f"{svc_tid}-") or tid.startswith(f"{svc_tid}_"):
            return service_targets[svc_tid]["provider"], svc_tid, None

    known_providers = set(providers_cfg.keys()) | {v["provider"] for v in service_targets.values()}
    for pname in sorted(known_providers, key=len, reverse=True):
        if tid.lower().startswith(f"{pname.lower()}-") or tid.lower().startswith(f"{pname.lower()}_"):
            return pname, None, None

    return "monitor", None, None


def _read_monitor_targets(
    monitor_db: Path | str | None,
    *,
    sample_limit: int = 50,
) -> tuple[list[dict], bool]:
    db = _open_readonly(monitor_db)
    if db is None:
        return [], False
    with closing(db):
        if not _table_exists(db, "targets") or not _table_exists(db, "samples"):
            return [], False
        db.execute("BEGIN")
        has_econ = _table_exists(db, "economics")
        target_cols = _columns(db, "targets")
        targets = db.execute("SELECT * FROM targets ORDER BY target").fetchall()
        out = []
        for trow in targets:
            tdict = dict(trow)
            tid = tdict["target"]
            sample_rows = db.execute(
                """SELECT id, target, at, outcome, http, reason, calls, headers_ms, ttft_ms,
                          total_ms, output_tokens, tps, stream_tps, skipped
                   FROM samples
                   WHERE target=? AND outcome IS NOT NULL
                   ORDER BY id DESC LIMIT ?""",
                (tid, sample_limit),
            ).fetchall()
            samples = [dict(r) for r in reversed(sample_rows)]
            latest_econ = None
            if has_econ and (tdict.get("audited") or "audited" not in target_cols):
                erow = db.execute(
                    """SELECT e.sample, e.signal, e.payload, s.at
                       FROM economics e JOIN samples s ON s.id = e.sample
                       WHERE s.target=?
                       ORDER BY e.sample DESC LIMIT 1""",
                    (tid,),
                ).fetchone()
                if erow:
                    latest_econ = {
                        "sample": erow["sample"],
                        "at": erow["at"],
                        "signal": erow["signal"],
                        "payload": parse_json(erow["payload"]),
                    }
            out.append(
                {
                    "target": tid,
                    "model": tdict.get("model"),
                    "api": tdict.get("api"),
                    "scenario": tdict.get("scenario"),
                    "state": tdict.get("state") or "unknown",
                    "blocked": tdict.get("blocked"),
                    "audit_state": tdict.get("audit_state") if "audit_state" in target_cols else None,
                    "audited": bool(tdict.get("audited")) if "audited" in target_cols else False,
                    "ended": tdict.get("ended"),
                    "samples": samples,
                    "latest_economics": latest_econ,
                }
            )
        return out, True


def _extract_monitor_signals(
    m_targets: list[dict],
    *,
    monitor_cfg_by_id: dict[str, dict],
    or_slug: str | None,
    openrouter_cache,
    thresholds: dict,
) -> dict:
    """Aggregate Uptime, Latency (+OpenRouter), Cache, and Tokens from linked monitor targets."""
    result = {
        "uptime_input": None,
        "uptime_meta": None,
        "latency_input": None,
        "latency_meta": None,
        "cache_input": None,
        "cache_meta": None,
        "tokens_input": None,
        "tokens_meta": None,
        "monitor_freshness_at": None,
        "monitor_targets": [t["target"] for t in m_targets],
    }
    if not m_targets:
        return result

    for t in m_targets:
        if t["samples"]:
            last_at = t["samples"][-1]["at"]
            result["monitor_freshness_at"] = max(result["monitor_freshness_at"] or 0, last_at)
        elif t.get("ended"):
            result["monitor_freshness_at"] = max(result["monitor_freshness_at"] or 0, t["ended"])

    # 1. Uptime target selection: text.sse -> text.json -> any non-reject_limit target.
    uptime_target = None
    for preferred in _UPTIME_PREFERRED_SCENARIOS:
        uptime_target = next((t for t in m_targets if t["scenario"] == preferred), None)
        if uptime_target:
            break
    if uptime_target is None:
        uptime_target = next((t for t in m_targets if t["scenario"] != "reject_limit.json"), None)
    if uptime_target is not None:
        stats = monitor_stats.summary(uptime_target["samples"])
        latest = uptime_target["samples"][-1] if uptime_target["samples"] else None
        raw_state = uptime_target["state"]
        # Slow latency states do not mean downtime; treat them as healthy for Uptime if latest outcome was ok.
        if raw_state in _SLOW_STATES:
            uptime_state = "healthy" if (latest and latest["outcome"] == "ok") else "unknown"
        else:
            uptime_state = raw_state
        single_failure = bool(
            uptime_state in ("healthy", "unknown")
            and latest is not None
            and latest["outcome"] not in ("ok", *_UPTIME_NOT_SENT)
        )
        result["uptime_input"] = {
            "state": uptime_state,
            "availability_pct": round(stats["availability_pct"], 2)
            if stats["availability_pct"] is not None
            else None,
            "single_failure": single_failure,
        }
        result["uptime_meta"] = {
            "source_target": uptime_target["target"],
            "scenario": uptime_target["scenario"],
            "samples": stats["samples"],
            "executed": stats["executed"],
            "passed": stats["passed"],
            "availability_pct": result["uptime_input"]["availability_pct"],
            "success_pct": round(stats["success_pct"], 2) if stats["success_pct"] is not None else None,
            "outcomes": stats["outcomes"],
            "latest_at": latest["at"] if latest else None,
        }

    # 2. Latency target selection: speed.sse -> text.sse -> any target with timing samples.
    latency_target = None
    for preferred in _LATENCY_PREFERRED_SCENARIOS:
        latency_target = next((t for t in m_targets if t["scenario"] == preferred), None)
        if latency_target:
            break
    if latency_target is None:
        latency_target = next(
            (
                t
                for t in m_targets
                if any(s.get("ttft_ms") is not None or s.get("total_ms") is not None for s in t["samples"])
            ),
            None,
        )
    if latency_target is not None:
        stats = monitor_stats.summary(latency_target["samples"])
        rolling = openrouter_latency.summarize_monitor_samples(
            latency_target["samples"],
            window=thresholds["or_window"],
        )
        mcfg = monitor_cfg_by_id.get(latency_target["target"]) or {}
        has_manual_limit = any(
            mcfg.get(k) is not None for k in ("max_ttft_ms", "max_total_ms", "min_stream_tps")
        )
        raw_state = latency_target["state"]
        sla_breach = bool(
            (raw_state == "slow_ttft" and mcfg.get("max_ttft_ms") is not None)
            or (raw_state == "slow_total" and mcfg.get("max_total_ms") is not None)
            or (raw_state == "slow_stream" and mcfg.get("min_stream_tps") is not None)
        )
        or_bench = None
        if openrouter_cache is not None and or_slug:
            try:
                or_bench = (
                    openrouter_cache.get(or_slug)
                    if hasattr(openrouter_cache, "get")
                    else openrouter_cache(or_slug)
                )
            except Exception:  # noqa: BLE001 - optional benchmark must never break dashboard
                or_bench = None

        ok_count = stats["passed"]
        lat_input = {
            "state": raw_state if raw_state in (*_SLOW_STATES, "healthy") else ("ok" if ok_count else "unknown"),
            "sample_count": rolling["sample_count"] if or_bench else ok_count,
            "has_manual_limit": has_manual_limit,
            "sla_breach": sla_breach,
            "degradation_pct": thresholds["or_degradation_pct"],
            "min_delta_ms": thresholds["or_min_delta_ms"],
            "min_or_samples": thresholds["or_min_samples"],
        }
        if or_bench:
            lat_input.update(
                or_ttft_p50_ms=or_bench.get("or_ttft_p50_ms"),
                or_throughput_p50=or_bench.get("or_throughput_p50"),
                our_ttft_p50_ms=rolling["our_ttft_p50_ms"],
                our_eff_tps_p50=rolling["our_eff_tps_p50"],
            )
        result["latency_input"] = lat_input
        result["latency_meta"] = {
            "source_target": latency_target["target"],
            "scenario": latency_target["scenario"],
            "ttft_ms": stats["ttft_ms"],
            "total_ms": stats["total_ms"],
            "tps": stats["tps"],
            "stream_tps": {**stats["stream_tps"], "reference_only": True},
            "rolling": rolling,
            "openrouter": or_bench,
            "openrouter_model": or_slug,
            "thresholds": {
                "or_degradation_pct": thresholds["or_degradation_pct"],
                "or_min_delta_ms": thresholds["or_min_delta_ms"],
                "or_min_samples": thresholds["or_min_samples"],
                "max_ttft_ms": mcfg.get("max_ttft_ms"),
                "max_total_ms": mcfg.get("max_total_ms"),
            },
            "latest_at": latency_target["samples"][-1]["at"] if latency_target["samples"] else None,
        }

    # 3. Cache target selection: cache.sse / cache.json -> any target with latest_economics.
    cache_target = next((t for t in m_targets if t["scenario"] in _CACHE_SCENARIOS), None)
    if cache_target is None:
        cache_target = next((t for t in m_targets if t["latest_economics"] is not None), None)
    if cache_target is not None and cache_target["latest_economics"] is not None:
        econ = cache_target["latest_economics"]
        payload = econ["payload"] or {}
        rows = [r for r in (payload.get("rows") or []) if isinstance(r, dict) and r.get("success")]
        warm_rows = [r for r in rows if r.get("stage") in ("repeat_1", "repeat_2")] or rows
        norm_rows = [
            {
                "usage_status": r.get("usage_status", "missing"),
                "input_tokens": r.get("input_tokens") if type(r.get("input_tokens")) is int else 0,
                "read_tokens": r.get("read_tokens"),
                "write_tokens": r.get("write_tokens"),
            }
            for r in warm_rows
        ]
        csum = meter.cache_summary(norm_rows) if norm_rows else {"read_known": 0, "read_share_pct": None}
        cache_status = payload.get("cache_status")
        if cache_status is None and cache_target["scenario"] not in _CACHE_SCENARIOS:
            if csum["read_known"] == 0:
                cache_status = "unknown"
            elif csum["read_tokens"] > 0:
                cache_status = "reuse"
            else:
                cache_status = "unknown"
        raw_hit = csum.get("read_share_pct")
        hit_pct = round(raw_hit, 1) if type(raw_hit) in (int, float) else None
        result["cache_input"] = {
            "status": cache_status,
            "hit_rate_pct": hit_pct,
            "read_known": csum.get("read_known", 0),
        }
        result["cache_meta"] = {
            "source_target": cache_target["target"],
            "scenario": cache_target["scenario"],
            "cache_status": cache_status,
            "hit_rate_pct": hit_pct,
            "read_tokens": csum.get("read_tokens"),
            "read_known": csum.get("read_known", 0),
            "at": econ["at"],
        }

    # 4. Tokens target selection: tokens.sse / tokens.json -> any target with latest_economics.
    token_target = next((t for t in m_targets if t["scenario"] in _TOKEN_SCENARIOS), None)
    if token_target is None:
        token_target = next((t for t in m_targets if t["latest_economics"] is not None), None)
    if token_target is not None and token_target["latest_economics"] is not None:
        econ = token_target["latest_economics"]
        payload = econ["payload"] or {}
        rows = [r for r in (payload.get("rows") or []) if isinstance(r, dict)]
        counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}

        statuses = [r.get("usage_status") for r in rows if r.get("usage_status")]
        if "invalid" in statuses:
            usage_status = "invalid"
        elif "missing" in statuses:
            usage_status = "missing"
        elif statuses:
            usage_status = "ok"
        else:
            usage_status = None

        usage_warning = next((r.get("usage_warning") for r in rows if r.get("usage_warning")), None)
        local_inputs = counts.get("local_inputs") or []
        local_short = local_inputs[0] if local_inputs and type(local_inputs[0]) is int else None
        short_row = next((r for r in rows if r.get("stage") == "short"), rows[0] if rows else None)
        reported_short = (
            short_row.get("input_tokens")
            if isinstance(short_row, dict) and type(short_row.get("input_tokens")) is int
            else None
        )
        base_overhead = (
            reported_short - local_short
            if type(reported_short) is int and type(local_short) is int
            else None
        )
        has_tokenizer = bool(counts.get("kind"))

        output_checks = [c for c in (counts.get("output_checks") or []) if isinstance(c, dict)]
        input_steps = [c for c in (counts.get("input_steps") or []) if isinstance(c, dict)]
        result["tokens_input"] = {
            "usage_status": usage_status,
            "usage_warning": usage_warning,
            "input_signal": counts.get("input_signal"),
            "output_signal": counts.get("output_signal"),
            "output_checks": output_checks,
            "reported_short": reported_short,
            "local_short": local_short,
            "base_overhead": base_overhead,
            "has_tokenizer": has_tokenizer,
            "max_base_overhead": thresholds["max_base_overhead"],
        }
        result["tokens_meta"] = {
            "source_target": token_target["target"],
            "scenario": token_target["scenario"],
            "usage_status": usage_status,
            "usage_warning": usage_warning,
            "input_signal": counts.get("input_signal"),
            "output_signal": counts.get("output_signal"),
            "reported_short": reported_short,
            "local_short": local_short,
            "base_overhead": base_overhead,
            "output_checks": output_checks,
            "input_steps": input_steps,
            "tokenizer": counts.get("kind"),
            "thresholds": {"max_base_overhead": thresholds["max_base_overhead"]},
            "at": econ["at"],
        }

    result["reported_tokens_by_scenario"] = _extract_reported_tokens_by_scenario(
        m_targets, monitor_cfg_by_id
    )
    return result


def _pair_id(provider: str, canon_model: str, api: str) -> str:
    return f"{provider}::{canon_model}::{api}"


def _build_pairs(
    service_db: Path | str | None = None,
    monitor_db: Path | str | None = None,
    *,
    monitor_config: dict | None = None,
    ui_config: dict | None = None,
    openrouter_cache=None,
    sample_limit: int = 50,
    now: int | None = None,
) -> tuple[list[dict], dict]:
    cfg = ui_config or {}
    providers_cfg = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    aliases = cfg.get("model_aliases") if isinstance(cfg.get("model_aliases"), dict) else {}
    or_overrides = cfg.get("openrouter_models") if isinstance(cfg.get("openrouter_models"), dict) else {}
    monitor_bindings = (
        cfg.get("monitor_bindings") if isinstance(cfg.get("monitor_bindings"), dict) else {}
    )
    thresholds = resolve_thresholds(cfg)
    monitor_cfg_by_id = _index_monitor_config(monitor_config)

    svc = _read_service_state(service_db)
    mon_targets, monitor_available = _read_monitor_targets(monitor_db, sample_limit=sample_limit)

    # Group entries by (provider, canonical_model, api).
    buckets: dict[tuple[str, str, str], dict] = {}
    service_target_to_key: dict[str, tuple[str, str, str]] = {}

    for tid, meta in sorted(svc["all_target_meta"].items()):
        canon = canonical_model(meta["model"], aliases=aliases)
        key = (meta["provider"], canon, meta["api"])
        service_target_to_key[tid] = key
        bucket = buckets.setdefault(
            key,
            {
                "provider": meta["provider"],
                "model": meta["model"],
                "canonical_model": canon,
                "api": meta["api"],
                "service_targets": [],
                "configured": False,
                "enabled": False,
                "monitor_targets": [],
            },
        )
        bucket["service_targets"].append(tid)
        bucket["configured"] = bucket["configured"] or meta["configured"]
        bucket["enabled"] = bucket["enabled"] or meta["enabled"]

    for mtarget in mon_targets:
        prov, linked_svc_tid, canon_override = _match_provider_for_monitor_target(
            mtarget,
            monitor_cfg_by_id=monitor_cfg_by_id,
            providers_cfg=providers_cfg,
            monitor_bindings=monitor_bindings,
            service_targets=svc["all_target_meta"],
        )
        if linked_svc_tid and linked_svc_tid in service_target_to_key:
            key = service_target_to_key[linked_svc_tid]
        else:
            canon = canon_override or canonical_model(mtarget["model"], aliases=aliases)
            key = (prov, canon, mtarget["api"] or "chat")
            buckets.setdefault(
                key,
                {
                    "provider": prov,
                    "model": mtarget["model"] or "",
                    "canonical_model": canon,
                    "api": mtarget["api"] or "chat",
                    "service_targets": [],
                    "configured": False,
                    "enabled": False,
                    "monitor_targets": [],
                },
            )
        buckets[key]["monitor_targets"].append(mtarget)

    prepared = []
    ref_api_by_model_api: dict[tuple[str, str], tuple[int, str, list[dict]]] = {}
    ref_tokens_by_model_api: dict[tuple[str, str], tuple[int, str, dict[tuple[str, int | None], dict]]] = {}
    for key in sorted(buckets):
        bucket = buckets[key]
        prov, canon, api = key
        # Prefer the service target with the most recent full job (or first configured target).
        svc_tid = None
        full_job = None
        daily_job = None
        for cand_tid in bucket["service_targets"]:
            cand_full = svc["full_jobs"].get(cand_tid)
            cand_daily = svc["daily_jobs"].get(cand_tid)
            if cand_full and (full_job is None or cand_full["id"] > full_job["id"]):
                full_job = cand_full
                svc_tid = cand_tid
            if cand_daily and (daily_job is None or cand_daily["id"] > daily_job["id"]):
                daily_job = cand_daily
        if svc_tid is None and bucket["service_targets"]:
            svc_tid = bucket["service_targets"][0]

        svc_sig = _extract_service_signals(full_job, daily_job)
        or_slug = openrouter_slug(bucket["model"], canonical=canon, overrides=or_overrides)
        mon_sig = _extract_monitor_signals(
            bucket["monitor_targets"],
            monitor_cfg_by_id=monitor_cfg_by_id,
            or_slug=or_slug,
            openrouter_cache=openrouter_cache,
            thresholds=thresholds,
        )
        pinfo = providers_cfg.get(prov) if isinstance(providers_cfg.get(prov), dict) else {}
        is_ref = bool(pinfo.get("reference"))
        if is_ref and svc_sig["api_rows"]:
            freshness = svc_sig["service_freshness_at"] or 0
            existing_ref = ref_api_by_model_api.get((canon, api))
            if existing_ref is None or freshness > existing_ref[0]:
                ref_api_by_model_api[(canon, api)] = (freshness, prov, svc_sig["api_rows"])
        if is_ref and mon_sig.get("reported_tokens_by_scenario"):
            mon_fresh = mon_sig["monitor_freshness_at"] or 0
            existing_tok = ref_tokens_by_model_api.get((canon, api))
            if existing_tok is None or mon_fresh > existing_tok[0]:
                ref_tokens_by_model_api[(canon, api)] = (
                    mon_fresh,
                    prov,
                    mon_sig["reported_tokens_by_scenario"],
                )
        prepared.append((key, bucket, svc_tid, svc_sig, or_slug, mon_sig, is_ref))

    pairs = []
    for key, bucket, svc_tid, svc_sig, or_slug, mon_sig, is_ref in prepared:
        prov, canon, api = key
        ref_entry = None if is_ref else ref_api_by_model_api.get((canon, api))
        ref_api_rows = ref_entry[2] if ref_entry else None
        ref_provider = ref_entry[1] if ref_entry else None

        tokens_input = dict(mon_sig["tokens_input"]) if mon_sig["tokens_input"] else None
        if (
            not is_ref
            and tokens_input
            and not tokens_input.get("has_tokenizer")
            and mon_sig.get("reported_tokens_by_scenario")
        ):
            ref_tok_entry = ref_tokens_by_model_api.get((canon, api))
            if ref_tok_entry:
                ref_cmp = _match_reference_tokens(
                    mon_sig["reported_tokens_by_scenario"],
                    ref_tok_entry[2],
                    ref_tok_entry[1],
                )
                if ref_cmp:
                    tokens_input["reference_comparison"] = ref_cmp

        excluded_scenarios = _catalog_excluded_scenarios(canon, bucket["model"], api)
        uptime_input = mon_sig["uptime_input"] or svc_sig["daily_uptime_fallback"]
        eval_res = verdict.evaluate(
            api_rows=svc_sig["api_rows"],
            reference_api_rows=ref_api_rows,
            excluded_scenarios=excluded_scenarios,
            quality=svc_sig["quality_input"],
            identity=svc_sig["identity_input"],
            trust=svc_sig["trust"],
            uptime=uptime_input,
            latency=mon_sig["latency_input"],
            cache=mon_sig["cache_input"],
            tokens=tokens_input,
        )

        # Attach structured UI display metadata to each dimension without changing status/reason.
        dims = {}
        api_meta = (
            {
                "source": svc_sig["api_source"],
                "total_scenarios": len(svc_sig["api_rows"] or ()),
                "capabilities": svc_sig["capabilities"],
                **(
                    {"reference_provider": ref_provider}
                    if ref_provider and eval_res["dimensions"]["api"]["details"].get("both_unsupported")
                    else {}
                ),
            }
            if svc_sig["api_rows"] is not None
            else None
        )
        meta_by_dim = {
            "uptime": mon_sig["uptime_meta"],
            "latency": mon_sig["latency_meta"],
            "cache": mon_sig["cache_meta"],
            "tokens": mon_sig["tokens_meta"],
            "api": api_meta,
            "identity": svc_sig["dubias_detail"],
            "quality": svc_sig["quality_detail"],
        }
        for name in verdict.DIMENSIONS:
            dim = dict(eval_res["dimensions"][name])
            dim["meta"] = meta_by_dim[name]
            dims[name] = dim

        pairs.append(
            {
                "pair_id": _pair_id(prov, canon, api),
                "provider": prov,
                "is_reference": is_ref,
                "model": bucket["model"],
                "canonical_model": canon,
                "openrouter_model": or_slug,
                "api": api,
                "service_target": svc_tid,
                "service_targets": bucket["service_targets"],
                "monitor_targets": mon_sig["monitor_targets"],
                "configured": bucket["configured"],
                "enabled": bucket["enabled"],
                "overall": eval_res["overall"],
                "coverage": eval_res["coverage"],
                "reasons": eval_res["reasons"],
                "dimensions": dims,
                "capabilities": svc_sig["capabilities"],
                "has_api_rows": bool(svc_sig["api_rows"]),
                "api_source": svc_sig["api_source"],
                "latest_full_job": svc_sig["latest_full_job"],
                "latest_daily_job": svc_sig["latest_daily_job"],
                "service_freshness_at": svc_sig["service_freshness_at"],
                "monitor_freshness_at": mon_sig["monitor_freshness_at"],
                "_api_rows": svc_sig["api_rows"],
                "_monitor_raw": bucket["monitor_targets"],
            }
        )

    context = {
        "generated_at": int(time.time()) if now is None else int(now),
        "thresholds": thresholds,
        "service": {
            "available": svc["available"],
            "mode": svc["mode"],
            "revision": svc["revision"],
            "enabled": svc["enabled"],
            "last_tick": svc["last_tick"],
        },
        "monitor_available": monitor_available,
        "providers_cfg": providers_cfg,
    }
    return pairs, context


def _public_pair(pair: dict) -> dict:
    return {k: v for k, v in pair.items() if not k.startswith("_")}


def build_matrix(
    service_db: Path | str | None = None,
    monitor_db: Path | str | None = None,
    *,
    monitor_config: dict | None = None,
    ui_config: dict | None = None,
    openrouter_cache=None,
    filters: dict | None = None,
    now: int | None = None,
) -> dict:
    """Build the provider x model traffic-light matrix with optional filters."""
    all_pairs, ctx = _build_pairs(
        service_db=service_db,
        monitor_db=monitor_db,
        monitor_config=monitor_config,
        ui_config=ui_config,
        openrouter_cache=openrouter_cache,
        now=now,
    )
    f = filters or {}
    f_provider = (f.get("provider") or "").strip().lower()
    f_model = (f.get("model") or "").strip().lower()
    f_api = (f.get("api") or "").strip().lower()
    f_status = (f.get("status") or "").strip().upper()

    filtered = []
    for pair in all_pairs:
        if f_provider and pair["provider"].lower() != f_provider:
            continue
        if f_model and f_model not in pair["canonical_model"].lower() and f_model not in pair["model"].lower():
            continue
        if f_api and pair["api"].lower() != f_api:
            continue
        if f_status and pair["overall"] != f_status:
            continue
        filtered.append(_public_pair(pair))

    counts = {level: 0 for level in verdict.LEVELS}
    for item in filtered:
        counts[item["overall"]] += 1

    all_providers = sorted({p["provider"] for p in all_pairs})
    providers_cfg = ctx["providers_cfg"]
    return {
        "format": "kya.ui.matrix/1",
        "generated_at": ctx["generated_at"],
        "service": ctx["service"],
        "monitor_available": ctx["monitor_available"],
        "thresholds": ctx["thresholds"],
        "summary": {
            "total": len(filtered),
            "unfiltered_total": len(all_pairs),
            "by_status": counts,
        },
        "facets": {
            "providers": [
                {
                    "name": name,
                    "reference": bool((providers_cfg.get(name) or {}).get("reference")),
                }
                for name in all_providers
            ],
            "models": sorted({p["canonical_model"] for p in all_pairs if p["canonical_model"]}),
            "apis": sorted({p["api"] for p in all_pairs if p["api"]}),
            "statuses": list(verdict.LEVELS),
        },
        "pairs": filtered,
    }


def _find_pair(all_pairs: list[dict], identifier: str) -> dict | None:
    for pair in all_pairs:
        if pair["pair_id"] == identifier or pair["service_target"] == identifier:
            return pair
        if identifier in pair["service_targets"]:
            return pair
    return None


def get_pair_detail(
    identifier: str,
    service_db: Path | str | None = None,
    monitor_db: Path | str | None = None,
    *,
    monitor_config: dict | None = None,
    ui_config: dict | None = None,
    openrouter_cache=None,
    sample_limit: int = 20,
    now: int | None = None,
) -> dict | None:
    """Return the full 7-direction card for one provider x model pair."""
    all_pairs, ctx = _build_pairs(
        service_db=service_db,
        monitor_db=monitor_db,
        monitor_config=monitor_config,
        ui_config=ui_config,
        openrouter_cache=openrouter_cache,
        sample_limit=max(sample_limit, 50),
        now=now,
    )
    pair = _find_pair(all_pairs, identifier)
    if pair is None:
        return None

    recent_samples = []
    for mt in pair["_monitor_raw"]:
        for s in mt["samples"][-sample_limit:]:
            recent_samples.append(
                {
                    "target": mt["target"],
                    "scenario": mt["scenario"],
                    **s,
                }
            )
    recent_samples.sort(key=lambda r: (r.get("at") or 0, r.get("id") or 0), reverse=True)

    return {
        "format": "kya.ui.pair/1",
        "generated_at": ctx["generated_at"],
        "thresholds": ctx["thresholds"],
        "pair": _public_pair(pair),
        "api_rows": pair["_api_rows"] or [],
        "recent_monitor_samples": recent_samples[:sample_limit],
    }


def compare_pairs(
    reference_id: str,
    candidate_id: str,
    service_db: Path | str | None = None,
    *,
    monitor_db: Path | str | None = None,
    monitor_config: dict | None = None,
    ui_config: dict | None = None,
    openrouter_cache=None,
    now: int | None = None,
) -> dict:
    """Compare capabilities of a candidate/reverser pair against a reference pair."""
    all_pairs, ctx = _build_pairs(
        service_db=service_db,
        monitor_db=monitor_db,
        monitor_config=monitor_config,
        ui_config=ui_config,
        openrouter_cache=openrouter_cache,
        now=now,
    )
    ref = _find_pair(all_pairs, reference_id)
    cand = _find_pair(all_pairs, candidate_id)
    if ref is None or cand is None:
        missing = reference_id if ref is None else candidate_id
        raise KeyError(f"unknown pair: {missing}")

    diff = verdict.compare_capabilities(ref["_api_rows"] or (), cand["_api_rows"] or ())
    warnings = []
    if ref["api"] != cand["api"]:
        warnings.append(f"different_api:{ref['api']}_vs_{cand['api']}")
    if ref["canonical_model"] != cand["canonical_model"]:
        warnings.append(f"different_model:{ref['canonical_model']}_vs_{cand['canonical_model']}")
    if ref["api_source"] == "daily_only" or cand["api_source"] == "daily_only":
        warnings.append("daily_only_source")
    if not ref["has_api_rows"] or not cand["has_api_rows"]:
        warnings.append("missing_api_rows")

    return {
        "format": "kya.ui.compare/1",
        "generated_at": ctx["generated_at"],
        "reference": {
            "pair_id": ref["pair_id"],
            "provider": ref["provider"],
            "model": ref["model"],
            "canonical_model": ref["canonical_model"],
            "api": ref["api"],
            "overall": ref["overall"],
            "api_source": ref["api_source"],
            "latest_full_job": ref["latest_full_job"],
        },
        "candidate": {
            "pair_id": cand["pair_id"],
            "provider": cand["provider"],
            "model": cand["model"],
            "canonical_model": cand["canonical_model"],
            "api": cand["api"],
            "overall": cand["overall"],
            "api_source": cand["api_source"],
            "latest_full_job": cand["latest_full_job"],
        },
        "warnings": warnings,
        "comparison": diff,
    }


def read_monitor_samples(
    monitor_db: Path | str | None,
    *,
    service_db: Path | str | None = None,
    monitor_config: dict | None = None,
    ui_config: dict | None = None,
    target: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    limit: int = 50,
) -> dict:
    """Read-only feed of recent monitor.sqlite samples with provider attribution."""
    limit = max(1, min(int(limit), 200))
    db = _open_readonly(monitor_db)
    if db is None:
        return {"format": "kya.ui.monitor_samples/1", "available": False, "samples": []}

    cfg = ui_config or {}
    providers_cfg = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    aliases = cfg.get("model_aliases") if isinstance(cfg.get("model_aliases"), dict) else {}
    monitor_bindings = (
        cfg.get("monitor_bindings") if isinstance(cfg.get("monitor_bindings"), dict) else {}
    )
    monitor_cfg_by_id = _index_monitor_config(monitor_config)
    svc = _read_service_state(service_db)

    with closing(db):
        if not _table_exists(db, "targets") or not _table_exists(db, "samples"):
            return {"format": "kya.ui.monitor_samples/1", "available": False, "samples": []}
        db.execute("BEGIN")
        has_econ = _table_exists(db, "economics")
        target_map = {}
        for row in db.execute("SELECT target, model, api, scenario, state FROM targets"):
            tdict = dict(row)
            prov, svc_tid, canon_override = _match_provider_for_monitor_target(
                tdict,
                monitor_cfg_by_id=monitor_cfg_by_id,
                providers_cfg=providers_cfg,
                monitor_bindings=monitor_bindings,
                service_targets=svc["all_target_meta"],
            )
            tdict["provider"] = prov
            tdict["service_target"] = svc_tid
            tdict["canonical_model"] = canon_override or canonical_model(tdict["model"], aliases=aliases)
            target_map[tdict["target"]] = tdict

        where = ["s.outcome IS NOT NULL"]
        params = []
        if target:
            where.append("s.target = ?")
            params.append(target)

        join_econ = "LEFT JOIN economics e ON e.sample = s.id" if has_econ else ""
        econ_col = ", e.signal AS economics_signal" if has_econ else ", NULL AS economics_signal"
        sql = (
            f"SELECT s.id, s.target, s.at, s.outcome, s.http, s.reason, s.calls, "
            f"s.headers_ms, s.ttft_ms, s.total_ms, s.output_tokens, s.tps, s.stream_tps{econ_col} "
            f"FROM samples s {join_econ} WHERE {' AND '.join(where)} ORDER BY s.id DESC LIMIT ?"
        )
        # Fetch extra rows if post-filtering by provider/model.
        fetch_limit = limit * 5 if (provider or model) else limit
        rows = db.execute(sql, (*params, fetch_limit)).fetchall()

        f_prov = (provider or "").strip().lower()
        f_model = (model or "").strip().lower()
        items = []
        for row in rows:
            tinfo = target_map.get(row["target"], {})
            prov = tinfo.get("provider", "monitor")
            canon = tinfo.get("canonical_model", "")
            raw_model = tinfo.get("model") or ""
            if f_prov and prov.lower() != f_prov:
                continue
            if f_model and f_model not in canon.lower() and f_model not in raw_model.lower():
                continue
            items.append(
                {
                    "id": row["id"],
                    "target": row["target"],
                    "provider": prov,
                    "model": raw_model,
                    "canonical_model": canon,
                    "api": tinfo.get("api"),
                    "scenario": tinfo.get("scenario"),
                    "at": row["at"],
                    "outcome": row["outcome"],
                    "http": row["http"],
                    "reason": row["reason"],
                    "calls": row["calls"],
                    "headers_ms": row["headers_ms"],
                    "ttft_ms": row["ttft_ms"],
                    "total_ms": row["total_ms"],
                    "output_tokens": row["output_tokens"],
                    "tps": row["tps"],
                    "stream_tps": row["stream_tps"],
                    "economics_signal": row["economics_signal"],
                }
            )
            if len(items) >= limit:
                break

        return {
            "format": "kya.ui.monitor_samples/1",
            "available": True,
            "samples": items,
        }
