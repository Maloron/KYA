"""Discover and draft native models from an in-memory LiteLLM snapshot."""

import re
from collections import Counter
from datetime import date, datetime

from .catalog import Catalog, Entry
from .common import label

_FLAGS = {
    "supports_native_streaming": "stream",
    "supports_function_calling": "tools",
    "supports_tool_choice": "choice",
    "supports_forced_tool_use": "forced",
    "supports_parallel_function_calling": "parallel",
    "supports_response_schema": "structured",
    "supports_vision": "image",
    "supports_pdf_input": "pdf",
    "supports_reasoning": "reasoning",
}
_ENDPOINTS = {"/v1/chat/completions": "chat", "/v1/responses": "responses"}
_FAMILIES = {
    "anthropic": r"claude-.+",
    "gemini": r"gemini/gemini-.+",
    "openai": r"gpt-.+|(?:o1|o3|o4-mini)(?:-.+)?",
}
# https://aistudio.google.com/docs/deprecations — these endpoints forward to
# a different model, even when the snapshot has no shutdown date.
GOOGLE_REDIRECTS = {
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-pro": "gemini-3.8-flash",
    "gemini-3.5-flash": "gemini-3.6-flash",
    "gemini-3.7-flash": "gemini-3.8-flash",
}
_SPECIALIZED = re.compile(r"(?:^|-)(?:audio|realtime|tts|gemma|robotics|search)(?:-|$)")
_PUBLIC_ID = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def _snapshot(snapshot, as_of):
    if not isinstance(snapshot, dict) or not snapshot:
        raise ValueError("Invalid LiteLLM snapshot")
    if "data" in snapshot or "fetched" in snapshot:
        fetched = snapshot.get("fetched")
        snapshot = snapshot.get("data")
        if not isinstance(snapshot, dict) or not isinstance(fetched, str):
            raise ValueError("Invalid LiteLLM snapshot")
        try:
            day = datetime.fromisoformat(fetched.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            raise ValueError("Invalid LiteLLM timestamp") from None
        if day != fetched[:10] or as_of is not None and as_of != day:
            raise ValueError("Inconsistent LiteLLM snapshot date")
        return snapshot, day
    try:
        day = date.fromisoformat(as_of).isoformat()
    except (TypeError, ValueError):
        raise ValueError("Raw LiteLLM models require an as_of date (YYYY-MM-DD)") from None
    if day != as_of:
        raise ValueError("Expected YYYY-MM-DD")
    return snapshot, day


def _native(models, model_id):
    direct, gemini = models.get(model_id), models.get(f"gemini/{model_id}")
    native = isinstance(direct, dict) and direct.get("litellm_provider") in ("openai", "anthropic")
    google = isinstance(gemini, dict) and gemini.get("litellm_provider") == "gemini"
    if native == google:
        raise ValueError("Expected exactly one native LiteLLM model per ID")
    return direct if native else gemini


def _apis(model):
    provider = model["litellm_provider"]
    mode = model.get("mode")
    for key in ("supported_modalities", "supported_input_modalities", "supported_output_modalities"):
        kinds = model.get(key, ["text"])
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds) or "text" not in kinds:
            raise ValueError("Expected text input and output")
    if "supported_endpoints" in model:
        endpoints = model["supported_endpoints"]
        if not isinstance(endpoints, list) or not all(isinstance(item, str) for item in endpoints):
            raise ValueError("Invalid LiteLLM endpoints")
        if provider == "openai":
            return [api for path, api in _ENDPOINTS.items() if path in endpoints]
        # A chat-mode record can still be limited to Realtime or Interactions.
        native = "/v1/messages" if provider == "anthropic" else "/v1beta/models/{model}:generateContent"
        if "/v1/chat/completions" not in endpoints and native not in endpoints:
            return []
    if provider == "openai":
        return [mode] if mode in ("chat", "responses") else []
    if mode != "chat":
        return []
    return ["messages" if provider == "anthropic" else "gemini"]


def _features(model):
    check, exclude = ["text"], []
    for field in (
        *_FLAGS,
        "supports_none_reasoning_effort",
        "supports_legacy_thinking",
        "supports_adaptive_thinking",
        "thinking_always_on",
    ):
        if field in model and not isinstance(model[field], bool):
            raise ValueError("Expected a boolean LiteLLM capability")
    for field, capability in _FLAGS.items():
        if field in model:
            (check if model[field] else exclude).append(capability)

    mode = "none"
    if model["litellm_provider"] == "openai":
        off = model.get("supports_none_reasoning_effort")
        if off is False:
            exclude.append("reasoning_off")
        if "reasoning" in check:
            mode = "effort"
            if off:
                check.append("reasoning_off")
    elif model["litellm_provider"] == "anthropic" and "reasoning" in check:
        if model.get("supports_adaptive_thinking"):
            mode = "adaptive"
        elif model.get("supports_legacy_thinking"):
            mode = "budget"
    if model.get("thinking_always_on") and "reasoning_off" not in exclude:
        exclude.append("reasoning_off")
    return check, exclude, mode


class _Excluded(ValueError):
    """Only fixed counters may reach a report."""


def _model_rows(models, model_id, day):
    if not _PUBLIC_ID.fullmatch(label(model_id)):
        raise ValueError("Expected a public model ID")
    model = _native(models, model_id)
    if model_id in GOOGLE_REDIRECTS or model_id.endswith("-latest"):
        raise _Excluded("alias")
    if model.get("mode") not in ("chat", "responses") or _SPECIALIZED.search(model_id):
        raise _Excluded("out_of_scope")
    if "deprecation_date" in model:
        value = model["deprecation_date"]
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError("Invalid deprecation date")
        if value <= day:
            raise _Excluded("deprecated")
    apis = _apis(model)
    if not apis:
        raise ValueError("No compatible LiteLLM API")
    check, exclude, mode = _features(model)
    rows = []
    for api in apis:
        row = {
            "id": model_id,
            "api": api,
            "source": "litellm",
            "as_of": day,
            "check": check,
            "exclude": exclude,
            "mode": mode,
        }
        rows.append(Entry.read(row).document())
    return rows


def draft(snapshot, ids, *, as_of=None) -> list[dict]:
    """Return fresh rows in selection order. A raw model map requires a date.

    Only public IDs are accepted. LiteLLM's gemini/ namespace is internal to
    the lookup. Missing flags stay unknown, even on a closely related model.
    """
    models, day = _snapshot(snapshot, as_of)
    if not isinstance(ids, (list, tuple)) or not ids or not all(isinstance(item, str) for item in ids):
        raise ValueError("Expected a nonempty selection of model IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Expected unique public model IDs")
    return [row for model_id in ids for row in _model_rows(models, model_id, day)]


def native_pair(model_id, api):
    """Only these public model/API pairs have corresponding native snapshots."""
    provider = {"chat": "openai", "responses": "openai", "messages": "anthropic", "gemini": "gemini"}[api]
    key = f"gemini/{model_id}" if provider == "gemini" else model_id
    return bool(re.fullmatch(_FAMILIES[provider], key) and _PUBLIC_ID.fullmatch(model_id))


def project(snapshot, *, as_of=None):
    """Project native text models only. Never copy unvalidated fields to a report."""
    models, day = _snapshot(snapshot, as_of)
    candidates = []
    rejected = Counter()
    has_models = False
    for key, model in models.items():
        if not isinstance(key, str) or not isinstance(model, dict):
            continue
        provider = model.get("litellm_provider")
        if not isinstance(provider, str) or not provider:
            continue
        has_models = True
        pattern = _FAMILIES.get(provider)
        if not pattern or not re.fullmatch(pattern, key):
            continue
        model_id = key.removeprefix("gemini/")
        try:
            rows = _model_rows(models, model_id, day)
        except _Excluded as exc:
            rejected[str(exc)] += 1
            continue
        except (ValueError, TypeError):
            rejected["invalid_or_unsupported"] += 1
            continue
        candidates.extend(rows)
    if not has_models:
        raise ValueError("Expected a mapping of LiteLLM models")
    return candidates, day, dict(rejected)


def discover(snapshot, catalog: Catalog, *, as_of=None) -> list[dict]:
    """List new exact model/API pairs for review without changing the catalog."""
    rows, day, _ = project(snapshot, as_of=as_of)
    known = {(entry.id, entry.api) for entry in catalog.entries}
    candidates = {(row["id"], row["api"]) for row in rows}
    return [{"id": name, "api": api, "as_of": day} for name, api in sorted(candidates - known)]
