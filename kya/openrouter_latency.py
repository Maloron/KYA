"""Optional OpenRouter public latency/throughput benchmark reader with local TTL caching.

Never logs or persists API keys. Works with a free OpenRouter account (no balance required).
"""

import http.client
import json
import os
import re
import time
from statistics import median

_HOST = "openrouter.ai"
_MODEL_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+$")


def _to_ms(value, *, unit="auto"):
    """Convert an OpenRouter latency number (seconds by default) to milliseconds."""
    if type(value) not in (int, float) or value <= 0:
        return None
    if unit == "ms":
        return float(value)
    if unit == "seconds":
        return float(value) * 1000.0
    # OpenRouter /endpoints reports p50 TTFT in fractional seconds (e.g. 0.45),
    # while some wrappers report milliseconds (e.g. 450). Values > 120 are treated as ms.
    return float(value) if value > 120 else float(value) * 1000.0


def _extract_p50(block):
    if isinstance(block, dict):
        return block.get("p50")
    if type(block) in (int, float):
        return block
    return None


def parse_endpoints_payload(payload: dict, *, preferred_providers=None, latency_unit="auto") -> dict | None:
    """Extract reference p50 TTFT (ms) and p50 throughput (tok/s) from OpenRouter /endpoints JSON."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    endpoints = data.get("endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        return None

    preferred = {p.lower() for p in (preferred_providers or ())}
    parsed = []
    for ep in endpoints:
        if not isinstance(ep, dict):
            continue
        provider = str(ep.get("provider_name") or ep.get("name") or "").strip()
        ttft_ms = _to_ms(_extract_p50(ep.get("latency_last_30m")), unit=latency_unit)
        tps = _extract_p50(ep.get("throughput_last_30m"))
        tps_val = float(tps) if type(tps) in (int, float) and tps > 0 else None
        if ttft_ms is None and tps_val is None:
            continue
        parsed.append(
            {
                "provider": provider or "unknown",
                "or_ttft_p50_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                "or_throughput_p50": round(tps_val, 2) if tps_val is not None else None,
            }
        )

    if not parsed:
        return None

    # Prefer explicit official/selected providers if present, otherwise use the fastest healthy TTFT endpoint.
    chosen = None
    if preferred:
        for item in parsed:
            if item["provider"].lower() in preferred:
                chosen = item
                break
    if chosen is None:
        with_ttft = [p for p in parsed if p["or_ttft_p50_ms"] is not None]
        chosen = min(with_ttft, key=lambda p: p["or_ttft_p50_ms"]) if with_ttft else parsed[0]

    return {
        "model": data.get("id"),
        "provider": chosen["provider"],
        "or_ttft_p50_ms": chosen["or_ttft_p50_ms"],
        "or_throughput_p50": chosen["or_throughput_p50"],
        "endpoints_count": len(parsed),
    }


def summarize_monitor_samples(samples, *, window: int = 5) -> dict:
    """Compute rolling median TTFT (ms) and effective throughput (output_tokens / total_s) over last N samples."""
    ok_samples = [
        s
        for s in (samples or ())
        if isinstance(s, dict) and s.get("outcome") in (None, "ok")
    ]
    recent = ok_samples[-window:] if window > 0 else ok_samples
    ttfts = [float(s["ttft_ms"]) for s in recent if type(s.get("ttft_ms")) in (int, float) and s["ttft_ms"] > 0]
    eff_tps = []
    for s in recent:
        total_ms = s.get("total_ms")
        out_tok = s.get("output_tokens")
        if type(total_ms) in (int, float) and total_ms > 0 and type(out_tok) in (int, float) and out_tok > 0:
            eff_tps.append(float(out_tok) / (float(total_ms) / 1000.0))

    return {
        "sample_count": len(recent),
        "our_ttft_p50_ms": round(median(ttfts), 2) if ttfts else None,
        "our_eff_tps_p50": round(median(eff_tps), 2) if eff_tps else None,
    }


def fetch_endpoints(model_slug: str, api_key: str, *, timeout_sec: int = 10) -> dict | None:
    """Fetch raw OpenRouter /api/v1/models/{author}/{slug}/endpoints JSON. Returns None on any error."""
    if not isinstance(model_slug, str) or not _MODEL_RE.fullmatch(model_slug):
        return None
    if not isinstance(api_key, str) or not api_key.strip():
        return None
    conn = http.client.HTTPSConnection(_HOST, timeout=timeout_sec)
    conn.debuglevel = 0
    try:
        conn.request(
            "GET",
            f"/api/v1/models/{model_slug}/endpoints",
            headers={"Authorization": "Bearer " + api_key.strip(), "Accept": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read(2 * 1024 * 1024)
        if resp.status != 200:
            return None
        return json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        conn.close()


class OpenRouterLatencyCache:
    """In-memory TTL cache for OpenRouter model latency benchmarks."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        ttl_sec: int = 600,
        timeout_sec: int = 10,
        fetcher=None,
        clock=time.monotonic,
    ):
        self._api_key = api_key
        self._ttl_sec = ttl_sec
        self._timeout_sec = timeout_sec
        self._fetcher = fetcher or fetch_endpoints
        self._clock = clock
        self._cache: dict[tuple[str, tuple[str, ...]], tuple[float, dict | None]] = {}

    def get(self, model_slug: str, *, preferred_providers=None) -> dict | None:
        key = self._api_key if self._api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        if not key:
            return None
        prefs = tuple(sorted(p.lower() for p in (preferred_providers or ())))
        cache_key = (model_slug, prefs)
        now = self._clock()
        hit = self._cache.get(cache_key)
        if hit is not None and (now - hit[0]) < self._ttl_sec:
            return hit[1]
        payload = self._fetcher(model_slug, key, timeout_sec=self._timeout_sec)
        parsed = parse_endpoints_payload(payload, preferred_providers=prefs) if payload else None
        self._cache[cache_key] = (now, parsed)
        return parsed
