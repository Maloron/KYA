"""Local loopback web server and UI API layer built on top of `kya.service_http`.

Strictly binds to loopback (`127.0.0.1` / `localhost`), protects write routes with
Host/Origin validation and a per-session CSRF token, runs at most one background
worker thread, and never sends provider API keys to the browser.
"""

from __future__ import annotations

import hmac
import http.client
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from contextlib import closing
from copy import copy
from http import HTTPStatus
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qsl, urlsplit
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from . import baseline, cadence, catalog, contract, extended, fingerprint, openrouter_latency, service_http, ui_data
from .common import label, parse_json
from .monitor_store import connect
from .service import Service
from .service_adapter import ProviderAdapter
from .service_store import Conflict, NotFound

FORMAT = "kya.ui/1"
_MAX_BODY = 1024 * 1024
_MAX_MODELS_BYTES = 4 * 1024 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_STATIC_DIR = Path(__file__).resolve().parent / "ui_static"
_STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}
_DEFAULT_CASES = ["text.json", "text.sse", "tool.json", "tool.sse"]
_DEFAULT_RATES = {
    "daily_usd": "0.0005",
    "api_usd": "0.01",
    "quality_usd": "0.005",
    "dubias_usd": None,
}
_URL_RE = re.compile(r"^https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?(?:/[a-zA-Z0-9._~-]+)*/?$")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_PROVIDER_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$")
_KEY_RE = re.compile(r"^[!-~]{1,4096}$")


def filter_cases_for_model(
    model_id: str,
    api: str,
    cases: list[str],
    *,
    aliases: dict[str, str] | None = None,
    catalog_obj: catalog.Catalog | None = None,
) -> list[str]:
    """Filter API scenarios against `models.json` using the canonical model ID.

    Removes scenarios explicitly marked `excluded/*` for `(canonical_model, api)` (treating
    Chat API targets as gateways via `gateway_chat=True`). When forced tool scenarios are
    excluded (`excluded/forced`) while non-forced tool calling is supported, appends
    `auto.json` if not already present so tool calling is still covered.
    """
    cat = catalog_obj or catalog.load_catalog()
    canon = ui_data.canonical_model(model_id, aliases=aliases)
    rule = next((row for row in cat.entries if row.id == canon and row.api == api), None)
    if rule is None and canon != model_id:
        rule = next((row for row in cat.entries if row.id == model_id and row.api == api), None)
    if rule is None:
        return list(cases)

    by_name = {c.name: c for c in extended.profile("extended")}
    gateway_chat = api == "chat"
    kept: list[str] = []
    dropped_forced = False
    for name in cases:
        case = by_name.get(name)
        if case is None:
            kept.append(name)
            continue
        reason = rule.skip_reason(case, gateway_chat=gateway_chat)
        if reason and reason.startswith("excluded/"):
            if reason == "excluded/forced":
                dropped_forced = True
            continue
        kept.append(name)

    if (
        dropped_forced
        and "auto.json" not in kept
        and "no_tool.json" not in kept
        and {"tools", "choice"} <= rule.check
        and "auto.json" in by_name
        and not (rule.skip_reason(by_name["auto.json"], gateway_chat=gateway_chat) or "").startswith("excluded/")
    ):
        kept.append("auto.json")

    return kept or list(cases)


def load_env_file(path: Path | str | None) -> dict[str, str]:
    """Read key=value pairs from a local .env file into a dict without mutating os.environ."""
    if not path:
        return {}
    resolved = Path(path)
    if not resolved.is_file():
        raise ValueError("env file not found")
    values: dict[str, str] = {}
    for raw_line in resolved.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if _ENV_NAME_RE.fullmatch(key) and val:
            values[key] = val
    return values


def parse_ui_config(doc: dict | None) -> dict:
    """Validate optional `kya.ui/1` host configuration. Never accepts secret API key values."""
    if not doc:
        return {
            "format": FORMAT,
            "providers": {},
            "model_aliases": {},
            "openrouter_models": {},
            "monitor_bindings": {},
            "thresholds": ui_data.default_thresholds(),
        }
    if not isinstance(doc, dict):
        raise ValueError("invalid ui config")
    if doc.get("format") not in (None, FORMAT):
        raise ValueError("unsupported ui config format")

    providers: dict[str, dict] = {}
    raw_providers = doc.get("providers") or {}
    if not isinstance(raw_providers, dict):
        raise ValueError("invalid providers")
    for name, info in raw_providers.items():
        if not isinstance(name, str) or not _PROVIDER_RE.fullmatch(name) or not isinstance(info, dict):
            raise ValueError(f"invalid provider: {name}")
        if any(forbidden in info for forbidden in ("api_key", "key", "secret", "token")):
            raise ValueError("do not store secrets in ui config; use key_env")
        base_url = info.get("base_url")
        if not isinstance(base_url, str) or not _URL_RE.fullmatch(base_url):
            raise ValueError(f"invalid base_url for {name}")
        parts = urlsplit(base_url)
        if not parts.hostname or parts.port == 0 or set(parts.path.split("/")) & {".", ".."}:
            raise ValueError(f"invalid base_url for {name}")
        key_env = info.get("key_env")
        if key_env is not None and (not isinstance(key_env, str) or not _ENV_NAME_RE.fullmatch(key_env)):
            raise ValueError(f"invalid key_env for {name}")
        auth = info.get("auth", "bearer")
        if auth not in ("bearer", "native"):
            raise ValueError(f"invalid auth for {name}")
        apis = info.get("apis") or ["chat"]
        if not isinstance(apis, list) or not apis or any(a not in contract.APIS for a in apis):
            raise ValueError(f"invalid apis for {name}")
        models_url = info.get("models_url")
        if models_url is not None and (not isinstance(models_url, str) or not _URL_RE.fullmatch(models_url)):
            raise ValueError(f"invalid models_url for {name}")
        extra_urls = info.get("extra_base_urls") or []
        if not isinstance(extra_urls, list) or any(
            not isinstance(u, str) or not _URL_RE.fullmatch(u) for u in extra_urls
        ):
            raise ValueError(f"invalid extra_base_urls for {name}")
        api_base_urls_raw = info.get("api_base_urls") or {}
        if not isinstance(api_base_urls_raw, dict):
            raise ValueError(f"invalid api_base_urls for {name}")
        api_base_urls: dict[str, str] = {}
        for api_name, api_url in api_base_urls_raw.items():
            if api_name not in contract.APIS or not isinstance(api_url, str) or not _URL_RE.fullmatch(api_url):
                raise ValueError(f"invalid api_base_urls for {name}")
            api_base_urls[api_name] = api_url.rstrip("/")
        merged_extra = list(dict.fromkeys([u.rstrip("/") for u in extra_urls] + list(api_base_urls.values())))
        default_cases = info.get("default_cases") or list(_DEFAULT_CASES)
        valid_cases = {c.name for c in extended.profile("extended")}
        if (
            not isinstance(default_cases, list)
            or not default_cases
            or any(c not in valid_cases for c in default_cases)
        ):
            raise ValueError(f"invalid default_cases for {name}")
        rates = dict(_DEFAULT_RATES)
        if isinstance(info.get("rates"), dict):
            for rk in _DEFAULT_RATES:
                if rk in info["rates"]:
                    rates[rk] = info["rates"][rk]
        providers[name] = {
            "base_url": base_url.rstrip("/"),
            "api_base_urls": api_base_urls,
            "models_url": models_url.rstrip("/") if models_url else None,
            "extra_base_urls": merged_extra,
            "key_env": key_env,
            "auth": auth,
            "apis": list(dict.fromkeys(apis)),
            "reference": bool(info.get("reference", False)),
            "default_cases": list(dict.fromkeys(default_cases)),
            "rates": rates,
        }

    aliases = doc.get("model_aliases") or {}
    or_models = doc.get("openrouter_models") or {}
    bindings = doc.get("monitor_bindings") or {}
    if not (isinstance(aliases, dict) and isinstance(or_models, dict) and isinstance(bindings, dict)):
        raise ValueError("invalid mapping sections")

    return {
        "format": FORMAT,
        "providers": providers,
        "model_aliases": dict(aliases),
        "openrouter_models": dict(or_models),
        "monitor_bindings": dict(bindings),
        "thresholds": ui_data.resolve_thresholds(doc),
    }


def _parse_models_payload(payload: dict) -> list[dict]:
    """Normalize OpenAI (`/models` -> `data`) and Gemini (`/v1beta/models` -> `models`) lists."""
    if not isinstance(payload, dict):
        return []
    items = []
    if isinstance(payload.get("data"), list):
        for entry in payload["data"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                continue
            mid = entry["id"].strip()
            if not mid:
                continue
            items.append(
                {
                    "id": mid,
                    "owned_by": entry.get("owned_by") if isinstance(entry.get("owned_by"), str) else None,
                }
            )
    elif isinstance(payload.get("models"), list):
        for entry in payload["models"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            mid = entry["name"].strip().removeprefix("models/")
            if not mid:
                continue
            items.append(
                {
                    "id": mid,
                    "owned_by": entry.get("displayName") if isinstance(entry.get("displayName"), str) else None,
                }
            )
    seen = set()
    unique = []
    for item in items:
        if item["id"] not in seen:
            seen.add(item["id"])
            unique.append(item)
    unique.sort(key=lambda x: x["id"].lower())
    return unique


def fetch_provider_models(provider_cfg: dict, api_key: str, *, timeout_sec: int = 15) -> list[dict]:
    """Fetch available models from a provider's `/models` endpoint over HTTPS."""
    if not isinstance(api_key, str) or not _KEY_RE.fullmatch(api_key):
        raise ValueError("missing_api_key")
    url = provider_cfg.get("models_url") or (provider_cfg["base_url"].rstrip("/") + "/models")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("invalid_models_url")
    headers = {"Accept": "application/json"}
    if provider_cfg.get("auth", "bearer") == "bearer":
        headers["Authorization"] = f"Bearer {api_key}"
    elif "gemini" in provider_cfg.get("apis", ()):
        headers["x-goog-api-key"] = api_key
    else:
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"

    conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout_sec)
    conn.debuglevel = 0
    try:
        conn.request("GET", parts.path or "/models", headers=headers)
        resp = conn.getresponse()
        raw = resp.read(_MAX_MODELS_BYTES + 1)
        if len(raw) > _MAX_MODELS_BYTES:
            raise ValueError("models_response_too_large")
        if resp.status != 200:
            raise RuntimeError(f"models_http_{resp.status}")
        payload = parse_json(raw.decode("utf-8"))
        return _parse_models_payload(payload)
    finally:
        conn.close()


def _make_target_id(provider: str, model: str, api: str, existing: set[str]) -> str:
    """Create a valid KYA target tag (<=32 chars, lowercase alnum + dash) unique within settings."""
    slug = re.sub(r"[^a-z0-9]+", "-", f"{provider}-{model}-{api}".lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug or not slug[0].isalpha():
        slug = "t-" + slug
    base = slug[:32].rstrip("-")
    if not baseline.valid_tag(base):
        base = "target"
    candidate = base
    idx = 2
    while candidate in existing or candidate == "reference":
        suffix = f"-{idx}"
        candidate = base[: 32 - len(suffix)].rstrip("-") + suffix
        idx += 1
    return candidate


def _has_running_jobs(service_db: Path | None) -> bool:
    if not service_db or not service_db.is_file() or service_db.stat().st_size == 0:
        return False
    with closing(connect(service_db, read_only=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        row = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='service_jobs'").fetchone()
        if not row:
            return False
        running = db.execute("SELECT 1 FROM service_jobs WHERE status='RUNNING' LIMIT 1").fetchone()
        return running is not None


class _CanonicalDetector:
    """Thin UI-host wrapper around `fingerprint.Detector` that resolves prefixed gateway IDs.

    Leaves `fingerprint.Detector` strict and untouched while allowing gateway models like
    `openai/gpt-5.6-luna` or `anthropic/claude-sonnet-4-6` to match the Dubias bank.
    """

    def __init__(self, inner):
        self._inner = inner
        self.built_at = getattr(inner, "built_at", None)
        self.bank_sha256 = getattr(inner, "bank_sha256", None)

    def __copy__(self):
        return _CanonicalDetector(copy(self._inner))

    def _resolve(self, model: str) -> str:
        if self._inner.supports(model):
            return model
        canon = ui_data.canonical_model(model)
        if canon and canon != model and self._inner.supports(canon):
            return canon
        return model

    def supports(self, model: str) -> bool:
        return self._inner.supports(self._resolve(model))

    def bank_model(self, model: str) -> str:
        return self._inner.bank_model(self._resolve(model))

    def challenges(self):
        return self._inner.challenges()

    def analyze(self, outputs, *, tag: str, model: str):
        return self._inner.analyze(outputs, tag=tag, model=self._resolve(model))


class UIWorker:
    """Single dedicated background worker thread owned by UIHost. Never spawns ad-hoc threads."""

    def __init__(self, service: Service, *, poll_seconds: int = 30, batch_size: int = 10):
        self._service = service
        self._poll_seconds = max(1, int(poll_seconds))
        self._batch_size = max(1, int(batch_size))
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.busy = False
        self.last_tick_at: int | None = None
        self.last_error: str | None = None
        self.last_jobs_count = 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self._stop.clear()
            self._wake.clear()
            self._thread = threading.Thread(target=self._loop, name="kya-ui-worker", daemon=True)
            self._thread.start()

    def wake(self) -> None:
        self._wake.set()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def run_once(self) -> dict:
        with self._lock:
            self.busy = True
            try:
                report = self._service.tick(limit=self._batch_size)
                self.last_tick_at = int(time.time())
                self.last_jobs_count = len(report.get("jobs") or [])
                self.last_error = None
                return report
            except Exception as exc:  # noqa: BLE001 - worker errors must stay safe and non-fatal
                self.last_tick_at = int(time.time())
                self.last_error = type(exc).__name__
                return {"jobs": [], "error": self.last_error}
            finally:
                self.busy = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            self.run_once()
            self._wake.wait(timeout=self._poll_seconds)


class UIHost:
    """Host controller combining Service, read-only monitor.sqlite, provider config, and 1 worker."""

    def __init__(
        self,
        *,
        service_db: Path | str | None = None,
        monitor_db: Path | str | None = None,
        monitor_config: dict | None = None,
        ui_config: dict | None = None,
        env_overrides: dict[str, str] | None = None,
        live_mode: bool = False,
        openrouter_cache=None,
        models_fetcher=None,
        detector=None,
        service: Service | None = None,
        enable_worker: bool = True,
        poll_seconds: int = 30,
        clock=time.time,
    ):
        self.service_db = Path(service_db).resolve() if service_db else None
        self.monitor_db = Path(monitor_db).resolve() if monitor_db else None
        self.monitor_config = monitor_config
        self.ui_config = parse_ui_config(ui_config)
        self._env = dict(env_overrides or {})
        self.live_mode = bool(live_mode)
        self.openrouter_cache = openrouter_cache
        self._models_fetcher = models_fetcher or fetch_provider_models
        self._detector = detector
        self._clock = clock
        self._csrf_token = secrets.token_urlsafe(32)
        self._lock = threading.Lock()

        if service is not None:
            self.service = service
            self.service_db = service.path
        elif self.service_db is not None:
            adapters = self._build_initial_adapters() if self.live_mode else None
            self.service = Service(self.service_db, adapters=adapters, clock=clock)
        else:
            self.service = None

        self.worker = (
            UIWorker(self.service, poll_seconds=poll_seconds)
            if (self.service is not None and enable_worker)
            else None
        )

    @property
    def csrf_token(self) -> str:
        return self._csrf_token

    def resolve_env(self, env_name: str | None) -> str | None:
        if not env_name:
            return None
        val = self._env.get(env_name)
        if val is None:
            val = os.environ.get(env_name)
        if isinstance(val, str) and _KEY_RE.fullmatch(val.strip()):
            return val.strip()
        return None

    def _make_adapter(self, provider: str, target_id: str, model: str, api: str) -> ProviderAdapter:
        pinfo = self.ui_config["providers"].get(provider)
        if not pinfo:
            raise ValueError(f"unknown provider: {provider}")
        key_env = pinfo.get("key_env")

        def key_source():
            val = self.resolve_env(key_env)
            if not val:
                raise RuntimeError("missing key")
            return val

        endpoint_base = (pinfo.get("api_base_urls") or {}).get(api) or pinfo["base_url"]
        wrapped_detector = (
            _CanonicalDetector(copy(self._detector)) if self._detector is not None else None
        )
        return ProviderAdapter(
            target=target_id,
            api=api,
            model=model,
            key_source=key_source,
            base_url=endpoint_base,
            auth=pinfo.get("auth", "bearer"),
            detector=wrapped_detector,
        )

    def _build_initial_adapters(self) -> dict:
        adapters = {}
        if not self.service_db or not self.service_db.is_file() or self.service_db.stat().st_size == 0:
            return adapters
        state = ui_data._read_service_state(self.service_db)
        for tid, meta in state["configured_targets"].items():
            prov = meta["provider"]
            if prov in self.ui_config["providers"]:
                key = (prov, tid, meta["model"], meta["api"])
                adapters[key] = self._make_adapter(prov, tid, meta["model"], meta["api"])
        return adapters

    def start(self) -> None:
        if self.worker is not None:
            self.worker.start()

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()

    def status_snapshot(self) -> dict:
        svc_settings = self.service.settings() if self.service is not None else None
        return {
            "format": "kya.ui.status/1",
            "live_mode": self.live_mode,
            "service_available": self.service is not None,
            "service_configured": bool(svc_settings and svc_settings.get("settings")),
            "dubias_available": self._detector is not None,
            "service_mode": svc_settings["mode"] if svc_settings else None,
            "service_enabled": bool(svc_settings["enabled"]) if svc_settings else False,
            "service_revision": svc_settings["revision"] if svc_settings else 0,
            "monitor_available": bool(
                self.monitor_db and self.monitor_db.is_file() and self.monitor_db.stat().st_size > 0
            ),
            "openrouter_enabled": self.openrouter_cache is not None,
            "worker": {
                "enabled": self.worker is not None,
                "running": self.worker.running if self.worker else False,
                "busy": self.worker.busy if self.worker else False,
                "last_tick_at": self.worker.last_tick_at if self.worker else None,
                "last_jobs_count": self.worker.last_jobs_count if self.worker else 0,
                "last_error": self.worker.last_error if self.worker else None,
            },
            "thresholds": self.ui_config["thresholds"],
        }

    def list_providers(self) -> dict:
        providers = []
        for name, info in sorted(self.ui_config["providers"].items()):
            providers.append(
                {
                    "name": name,
                    "base_url": info["base_url"],
                    "auth": info["auth"],
                    "apis": info["apis"],
                    "reference": info["reference"],
                    "key_env": info["key_env"],
                    "key_configured": self.resolve_env(info["key_env"]) is not None,
                    "default_cases": info["default_cases"],
                }
            )
        return {"format": "kya.ui.providers/1", "live_mode": self.live_mode, "providers": providers}

    def list_provider_models(self, provider: str) -> dict:
        if provider not in self.ui_config["providers"]:
            raise NotFound("unknown provider")
        pinfo = self.ui_config["providers"][provider]
        if not self.live_mode and self._models_fetcher is fetch_provider_models:
            raise Conflict("live_mode_required")
        api_key = self.resolve_env(pinfo.get("key_env"))
        if not api_key and self._models_fetcher is fetch_provider_models:
            raise Conflict("missing_api_key")

        raw_models = self._models_fetcher(pinfo, api_key or "")
        configured_pairs = set()
        if self.service is not None:
            snap = self.service.settings()
            for row in (snap.get("settings") or {}).get("targets") or ():
                if row["provider"] == provider:
                    configured_pairs.add((row["model"], row["api"]))

        aliases = self.ui_config["model_aliases"]
        or_overrides = self.ui_config["openrouter_models"]
        enriched = []
        for item in raw_models:
            mid = item["id"]
            canon = ui_data.canonical_model(mid, aliases=aliases)
            enriched.append(
                {
                    "id": mid,
                    "canonical_model": canon,
                    "openrouter_model": ui_data.openrouter_slug(mid, canonical=canon, overrides=or_overrides),
                    "owned_by": item.get("owned_by"),
                    "configured_apis": sorted(a for m, a in configured_pairs if m == mid),
                }
            )
        return {
            "format": "kya.ui.models/1",
            "provider": provider,
            "apis": pinfo["apis"],
            "default_cases": pinfo["default_cases"],
            "models": enriched,
        }

    def add_targets(self, payload: dict) -> dict:
        """Variant B: add selected models from `/models` into `service.sqlite` safely."""
        if self.service is None:
            raise NotFound("service_not_configured")
        if not isinstance(payload, dict):
            raise ValueError("invalid payload")
        provider = payload.get("provider")
        if not isinstance(provider, str) or provider not in self.ui_config["providers"]:
            raise ValueError("unknown provider")
        models = payload.get("models")
        if not isinstance(models, list) or not (1 <= len(models) <= 50):
            raise ValueError("select 1 to 50 models")
        pinfo = self.ui_config["providers"][provider]
        api = payload.get("api") or pinfo["apis"][0]
        if api not in contract.APIS:
            raise ValueError("invalid api")
        explicit_cases = payload.get("cases")
        cases = explicit_cases or pinfo["default_cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("invalid cases")
        revision = payload.get("revision")
        if type(revision) is not int or revision < 0:
            raise ValueError("invalid revision")

        with self._lock:
            if _has_running_jobs(self.service_db):
                raise Conflict("job_running")

            snap = self.service.settings()
            if snap["revision"] != revision:
                raise Conflict("reload settings")

            current = snap["settings"] or {
                "format": "kya.service/1",
                "monthly_budget_usd": "20.00",
                "monthly_calls": 5000,
                "grace_sec": 900,
                "targets": [],
            }
            targets = [dict(t) for t in current["targets"]]
            existing_ids = {t["id"] for t in targets}
            existing_keys = {(t["provider"], t["model"], t["api"]) for t in targets}

            added = []
            skipped = []
            rates = pinfo["rates"]
            for raw_model in models:
                if not isinstance(raw_model, str) or not raw_model.strip():
                    raise ValueError("invalid model")
                model_id = raw_model.strip()
                if (provider, model_id, api) in existing_keys:
                    skipped.append(model_id)
                    continue
                tid = _make_target_id(provider, model_id, api, existing_ids)
                existing_ids.add(tid)
                existing_keys.add((provider, model_id, api))
                model_cases = (
                    list(cases)
                    if explicit_cases
                    else filter_cases_for_model(
                        model_id,
                        api,
                        cases,
                        aliases=self.ui_config.get("model_aliases"),
                    )
                )
                row = {
                    "id": tid,
                    "provider": provider,
                    "model": model_id,
                    "api": api,
                    "enabled": True,
                    "daily_hours": [0, 8, 16],
                    "weekly_hour": 4,
                    "weekday": 0,
                    "daily_case": "text.sse",
                    "cases": model_cases,
                    "daily_usd": rates["daily_usd"],
                    "api_usd": rates["api_usd"],
                    "quality_usd": rates["quality_usd"],
                    "dubias_usd": rates["dubias_usd"],
                }
                targets.append(row)
                added.append({"id": tid, "provider": provider, "model": model_id, "api": api})

            if not added:
                return {
                    "format": "kya.ui.targets_added/1",
                    "added": [],
                    "skipped": skipped,
                    "paused_by_configure": False,
                    "settings": snap,
                }

            new_settings = dict(current, targets=targets)
            # Bind adapters dynamically before calling configure() in adapter mode.
            if self.service.mode == "adapter":
                for item in added:
                    route_key = (item["provider"], item["id"], item["model"], item["api"])
                    if route_key not in self.service._adapters:
                        self.service._adapters[route_key] = self._make_adapter(
                            item["provider"], item["id"], item["model"], item["api"]
                        )

            saved = self.service.configure(new_settings, expected_revision=revision)
            return {
                "format": "kya.ui.targets_added/1",
                "added": added,
                "skipped": skipped,
                "paused_by_configure": True,
                "settings": saved,
            }

    def trigger_tick(self, *, sync: bool = False) -> dict:
        if self.service is None:
            raise NotFound("service_not_configured")
        if sync or self.worker is None:
            if self.worker is not None:
                return {"format": "kya.ui.tick/1", "mode": "sync", "report": self.worker.run_once()}
            return {"format": "kya.ui.tick/1", "mode": "sync", "report": self.service.tick(limit=10)}
        self.worker.wake()
        return {"format": "kya.ui.tick/1", "mode": "woken", "worker_running": self.worker.running}


def _is_loopback_host(host_header: str) -> bool:
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if raw.startswith("[::1]"):
        rest = raw[5:]
        return rest == "" or (rest.startswith(":") and rest[1:].isdigit())
    host, sep, port = raw.partition(":")
    if sep and not port.isdigit():
        return False
    return host in ("127.0.0.1", "localhost")


def _is_loopback_origin(origin: str) -> bool:
    if not origin:
        return True
    parts = urlsplit(origin.strip())
    if parts.scheme != "http" or not parts.hostname:
        return False
    return parts.hostname.lower() in _LOOPBACK_HOSTS


def _read_json_body(environ) -> dict:
    media = environ.get("CONTENT_TYPE", "").strip().lower()
    if not re.fullmatch(r'application/json(?:[ \t]*;[ \t]*charset[ \t]*=[ \t]*(?:utf-8|"utf-8"))?', media):
        raise ValueError("unsupported_media_type")
    raw_len = environ.get("CONTENT_LENGTH", "")
    if not raw_len.isdigit():
        raise ValueError("invalid_length")
    length = int(raw_len)
    if length < 1 or length > _MAX_BODY:
        raise ValueError("body_too_large")
    raw = environ["wsgi.input"].read(length)
    if len(raw) != length:
        raise ValueError("truncated_body")
    body = parse_json(raw.decode("utf-8"))
    if not isinstance(body, dict):
        raise ValueError("expected_object")
    return body


def _parse_query(raw: str, allowed: set[str]) -> dict[str, str]:
    if not raw:
        return {}
    if len(raw) > 2048:
        raise ValueError("query_too_long")
    pairs = parse_qsl(raw, keep_blank_values=False, strict_parsing=True, max_num_fields=len(allowed) + 2)
    params = dict(pairs)
    if not params.keys() <= allowed:
        raise ValueError("unexpected_query_param")
    return params


def create_ui_app(host: UIHost, *, static_dir: Path | None = None):
    """Create the local WSGI application wrapping `service_http.create_app` + UI routes."""
    assets_dir = Path(static_dir) if static_dir is not None else _STATIC_DIR

    def _authorize_service(environ, scope: str) -> bool:
        if not _is_loopback_host(environ.get("HTTP_HOST", "")):
            return False
        if scope == "read":
            return True
        if not _is_loopback_origin(environ.get("HTTP_ORIGIN", "")):
            return False
        token = environ.get("HTTP_X_KYA_CSRF", "")
        return bool(token) and hmac.compare_digest(token, host.csrf_token)

    svc_wsgi = service_http.create_app(host.service, _authorize_service) if host.service is not None else None

    def _json_response(start_response, status: int, data: dict, method: str = "GET"):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        headers = [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("Content-Length", str(len(body))),
        ]
        start_response(f"{status} {HTTPStatus(status).phrase}", headers)
        return [b"" if method == "HEAD" else body]

    def app(environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET")
        path = environ.get("PATH_INFO", "/")

        if not _is_loopback_host(environ.get("HTTP_HOST", "")):
            return _json_response(start_response, 403, {"error": "forbidden_host"}, method)

        # Static HTML / CSS / JS assets
        if path in ("/", "/index.html"):
            if method not in ("GET", "HEAD"):
                return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
            index_path = assets_dir / "index.html"
            if not index_path.is_file():
                return _json_response(start_response, 404, {"error": "ui_assets_missing"}, method)
            html = index_path.read_text(encoding="utf-8").replace("__KYA_CSRF_TOKEN__", host.csrf_token)
            body = html.encode("utf-8")
            headers = [
                ("Content-Type", _STATIC_TYPES["index.html"]),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                ("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:;"),
                ("Content-Length", str(len(body))),
            ]
            start_response("200 OK", headers)
            return [b"" if method == "HEAD" else body]

        if path.startswith("/static/"):
            if method not in ("GET", "HEAD"):
                return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
            name = path.removeprefix("/static/")
            if name not in _STATIC_TYPES or "/" in name or "\\" in name:
                return _json_response(start_response, 404, {"error": "not_found"}, method)
            asset = assets_dir / name
            if not asset.is_file():
                return _json_response(start_response, 404, {"error": "not_found"}, method)
            body = asset.read_bytes()
            headers = [
                ("Content-Type", _STATIC_TYPES[name]),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                ("Content-Length", str(len(body))),
            ]
            start_response("200 OK", headers)
            return [b"" if method == "HEAD" else body]

        # New UI endpoints under /v1/ui/*
        if path.startswith("/v1/ui/"):
            is_write = method not in ("GET", "HEAD")
            if is_write:
                if not _is_loopback_origin(environ.get("HTTP_ORIGIN", "")):
                    return _json_response(start_response, 403, {"error": "forbidden_origin"}, method)
                token = environ.get("HTTP_X_KYA_CSRF", "")
                if not token or not hmac.compare_digest(token, host.csrf_token):
                    return _json_response(start_response, 403, {"error": "invalid_csrf"}, method)
            try:
                query = environ.get("QUERY_STRING", "")
                if path == "/v1/ui/status":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    return _json_response(start_response, 200, host.status_snapshot(), method)

                if path == "/v1/ui/matrix":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    params = _parse_query(query, {"provider", "model", "api", "status"})
                    data = ui_data.build_matrix(
                        service_db=host.service_db,
                        monitor_db=host.monitor_db,
                        monitor_config=host.monitor_config,
                        ui_config=host.ui_config,
                        openrouter_cache=host.openrouter_cache,
                        filters=params,
                    )
                    return _json_response(start_response, 200, data, method)

                if path == "/v1/ui/pair":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    params = _parse_query(query, {"id", "limit"})
                    pid = params.get("id")
                    if not pid:
                        raise ValueError("missing id")
                    limit = int(params["limit"]) if "limit" in params and params["limit"].isdigit() else 20
                    detail = ui_data.get_pair_detail(
                        pid,
                        service_db=host.service_db,
                        monitor_db=host.monitor_db,
                        monitor_config=host.monitor_config,
                        ui_config=host.ui_config,
                        openrouter_cache=host.openrouter_cache,
                        sample_limit=limit,
                    )
                    if detail is None:
                        raise NotFound("pair_not_found")
                    return _json_response(start_response, 200, detail, method)

                if path == "/v1/ui/compare":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    params = _parse_query(query, {"reference", "candidate"})
                    ref_id = params.get("reference")
                    cand_id = params.get("candidate")
                    if not ref_id or not cand_id:
                        raise ValueError("missing reference or candidate")
                    cmp_res = ui_data.compare_pairs(
                        ref_id,
                        cand_id,
                        service_db=host.service_db,
                        monitor_db=host.monitor_db,
                        monitor_config=host.monitor_config,
                        ui_config=host.ui_config,
                        openrouter_cache=host.openrouter_cache,
                    )
                    return _json_response(start_response, 200, cmp_res, method)

                if path == "/v1/ui/monitor-samples":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    params = _parse_query(query, {"target", "provider", "model", "limit"})
                    limit = int(params["limit"]) if "limit" in params and params["limit"].isdigit() else 50
                    feed = ui_data.read_monitor_samples(
                        host.monitor_db,
                        service_db=host.service_db,
                        monitor_config=host.monitor_config,
                        ui_config=host.ui_config,
                        target=params.get("target"),
                        provider=params.get("provider"),
                        model=params.get("model"),
                        limit=limit,
                    )
                    return _json_response(start_response, 200, feed, method)

                if path == "/v1/ui/providers":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    return _json_response(start_response, 200, host.list_providers(), method)

                if path == "/v1/ui/models":
                    if method != "GET":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    params = _parse_query(query, {"provider"})
                    provider = params.get("provider")
                    if not provider:
                        raise ValueError("missing provider")
                    return _json_response(start_response, 200, host.list_provider_models(provider), method)

                if path == "/v1/ui/targets/add":
                    if method != "POST":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    body = _read_json_body(environ)
                    res = host.add_targets(body)
                    return _json_response(start_response, 200, res, method)

                if path == "/v1/ui/tick":
                    if method != "POST":
                        return _json_response(start_response, 405, {"error": "method_not_allowed"}, method)
                    raw_len = environ.get("CONTENT_LENGTH", "0")
                    body = _read_json_body(environ) if raw_len not in ("", "0") else {}
                    res = host.trigger_tick(sync=bool(body.get("sync")))
                    return _json_response(start_response, 202, res, method)

                return _json_response(start_response, 404, {"error": "not_found"}, method)
            except KeyError:
                return _json_response(start_response, 404, {"error": "not_found"}, method)
            except NotFound as exc:
                return _json_response(start_response, 404, {"error": str(exc) or "not_found"}, method)
            except Conflict as exc:
                return _json_response(start_response, 409, {"error": str(exc) or "conflict"}, method)
            except ValueError as exc:
                return _json_response(start_response, 400, {"error": str(exc) or "invalid_request"}, method)
            except RuntimeError as exc:
                return _json_response(start_response, 502, {"error": str(exc) or "upstream_error"}, method)
            except Exception:  # noqa: BLE001 - never expose local paths or credentials
                return _json_response(start_response, 500, {"error": "internal_error"}, method)

        # Delegate existing /v1/* service_http routes untouched.
        if path.startswith("/v1/") and svc_wsgi is not None:
            captured_status = []

            def _capture_start(status_str, response_headers, exc_info=None):
                captured_status.append(status_str)
                if exc_info is not None:
                    return start_response(status_str, response_headers, exc_info)
                return start_response(status_str, response_headers)

            result = svc_wsgi(environ, _capture_start)
            if (
                captured_status
                and captured_status[0].startswith(("200", "202"))
                and ((method == "POST" and path == "/v1/onboarding") or (method == "PUT" and path == "/v1/schedule"))
                and host.worker is not None
            ):
                host.worker.wake()
            return result

        return _json_response(start_response, 404, {"error": "not_found"}, method)

    return app


class _QuietHandler(WSGIRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return


class _ThreadedWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True
    allow_reuse_address = True


def register(sub) -> None:
    p = sub.add_parser("ui", allow_abbrev=False, help="Локальный веб-интерфейс светофора и истории KYA")
    p.add_argument("--service-db", type=Path, help="Путь к service.sqlite")
    p.add_argument("--monitor-db", type=Path, help="Путь к monitor.sqlite (только чтение)")
    p.add_argument("--monitor-config", type=Path, help="Родной JSON-конфиг monitor для авто-связки провайдеров")
    p.add_argument("--config", type=Path, help="Конфиг локального UI (kya.ui/1, без секретов)")
    p.add_argument("--env-file", type=Path, help="Локальный .env с ключами (используется только в --live или для OpenRouter)")
    p.add_argument("--dubias-root", type=Path, help="Локальный каталог Dubias для проверок Model identity в --live")
    p.add_argument("--live", action="store_true", help="Разрешить живые запросы к провайдерам и /models")
    p.add_argument(
        "--openrouter-latency",
        action="store_true",
        help="Включить бесплатное сравнение Latency с OpenRouter /endpoints (нужен OPENROUTER_API_KEY)",
    )
    p.add_argument("--host", default="127.0.0.1", help="Только loopback (по умолчанию 127.0.0.1)")
    p.add_argument("--port", type=int, default=8787, help="Локальный TCP-порт (по умолчанию 8787)")
    p.add_argument("--poll-seconds", type=int, default=30, help="Интервал опроса очереди воркером")
    p.add_argument("--no-worker", action="store_true", help="Не запускать фоновый поток-исполнитель")


def main(args) -> int:
    if args.host not in _LOOPBACK_HOSTS:
        print("UI сервер KYA разрешено запускать только на 127.0.0.1 / localhost.", file=sys.stderr)
        return 2
    if not 1 <= args.port <= 65535:
        print("Укажите корректный TCP-порт от 1 до 65535.", file=sys.stderr)
        return 2
    try:
        ui_cfg = parse_json(args.config.read_bytes()) if args.config else None
        mon_cfg = parse_json(args.monitor_config.read_bytes()) if args.monitor_config else None
        env_map = load_env_file(args.env_file) if args.env_file else {}
        or_cache = None
        if args.openrouter_latency:
            or_key = env_map.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
            if or_key:
                or_cache = openrouter_latency.OpenRouterLatencyCache(api_key=or_key)

        detector = fingerprint.Detector(args.dubias_root) if getattr(args, "dubias_root", None) else None

        host = UIHost(
            service_db=args.service_db,
            monitor_db=args.monitor_db,
            monitor_config=mon_cfg,
            ui_config=ui_cfg,
            env_overrides=env_map,
            live_mode=bool(args.live),
            openrouter_cache=or_cache,
            detector=detector,
            enable_worker=not args.no_worker,
            poll_seconds=args.poll_seconds,
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Ошибка запуска UI: {exc}", file=sys.stderr)
        return 2

    wsgi_app = create_ui_app(host)
    server = make_server(
        args.host,
        args.port,
        wsgi_app,
        server_class=_ThreadedWSGIServer,
        handler_class=_QuietHandler,
    )
    host.start()
    mode_label = "LIVE (adapter)" if host.live_mode else "OFFLINE / simulation"
    print(f"KYA UI запущен: http://{args.host}:{args.port} [{mode_label}] (Ctrl+C для остановки)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        host.stop()
    return 0
