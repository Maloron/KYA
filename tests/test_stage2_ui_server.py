"""Unit tests for Stage 2 Task 3 local UI server, security, single worker, and `/models` flow."""

from __future__ import annotations

import json
import sqlite3
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from wsgiref.util import setup_testing_defaults

import pytest

from kya import service_store, ui_server
from kya.service import Service


def _call_wsgi(app, route: str, method: str = "GET", data=None, *, host: str = "127.0.0.1:8787", csrf: str | None = None, origin: str | None = None):
    path, _, query = route.partition("?")
    raw = b""
    headers = {"HTTP_HOST": host}
    if data is not None:
        raw = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        headers["CONTENT_TYPE"] = "application/json; charset=utf-8"
    headers["CONTENT_LENGTH"] = str(len(raw))
    if csrf is not None:
        headers["HTTP_X_KYA_CSRF"] = csrf
    if origin is not None:
        headers["HTTP_ORIGIN"] = origin
    env = {
        "REQUEST_METHOD": method,
        "SCRIPT_NAME": "",
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "wsgi.input": BytesIO(raw),
        **headers,
    }
    setup_testing_defaults(env)
    start = Mock()
    body = b"".join(app(env, start))
    status_str, resp_headers = start.call_args.args
    return int(status_str[:3]), dict(resp_headers), body


def _sample_ui_config() -> dict:
    return {
        "format": "kya.ui/1",
        "providers": {
            "requesty": {
                "base_url": "https://router.requesty.ai/v1",
                "key_env": "REQUESTY_KEY",
                "auth": "bearer",
                "apis": ["chat", "messages"],
                "reference": True,
            },
            "routapi": {
                "base_url": "https://api.routapi.com/v1",
                "key_env": "ROUTAPI_KEY",
                "auth": "bearer",
                "apis": ["chat"],
                "reference": False,
            },
        },
        "thresholds": {"max_base_overhead": 100},
    }


def test_parse_ui_config_validates_example_and_rejects_secrets_and_http():
    example_path = Path(__file__).resolve().parent.parent / "ui.example.json"
    parsed = ui_server.parse_ui_config(json.loads(example_path.read_text(encoding="utf-8")))
    assert "requesty" in parsed["providers"]
    assert parsed["providers"]["requesty"]["reference"] is True

    with pytest.raises(ValueError, match="secrets"):
        ui_server.parse_ui_config(
            {"providers": {"bad": {"base_url": "https://api.example.com/v1", "api_key": "sk-secret"}}}
        )

    with pytest.raises(ValueError, match="base_url"):
        ui_server.parse_ui_config(
            {"providers": {"bad": {"base_url": "http://api.example.com/v1", "key_env": "BAD_KEY"}}}
        )


def test_host_origin_csrf_and_static_security_boundaries(tmp_path):
    svc_path = tmp_path / "service.sqlite"
    host = ui_server.UIHost(
        service_db=svc_path,
        ui_config=_sample_ui_config(),
        env_overrides={"ROUTAPI_KEY": "sk-super-secret-do-not-leak"},
        live_mode=False,
        enable_worker=False,
    )
    app = ui_server.create_ui_app(host)

    # 1. Non-loopback Host is always rejected (DNS rebinding protection)
    status, _, body = _call_wsgi(app, "/v1/ui/status", host="evil.example:8787")
    assert status == 403
    assert json.loads(body)["error"] == "forbidden_host"

    status, _, _ = _call_wsgi(app, "/", host="192.168.0.10:8787")
    assert status == 403

    # 2. Index HTML injects CSRF token and sets CSP + no-store
    status, hdrs, body = _call_wsgi(app, "/")
    assert status == 200
    assert host.csrf_token.encode() in body
    assert "Content-Security-Policy" in hdrs
    assert hdrs["Cache-Control"] == "no-store"

    # 3. Path traversal on /static/ is blocked
    status, _, _ = _call_wsgi(app, "/static/../ui_server.py")
    assert status == 404

    # 4. Providers list NEVER exposes the raw secret value
    status, _, body = _call_wsgi(app, "/v1/ui/providers")
    assert status == 200
    assert b"sk-super-secret" not in body
    providers = {p["name"]: p for p in json.loads(body)["providers"]}
    assert providers["routapi"]["key_configured"] is True
    assert providers["requesty"]["key_configured"] is False

    # 5. Write routes reject missing CSRF, wrong CSRF, and non-loopback Origin
    payload = {"provider": "routapi", "models": ["gpt-5.4"], "api": "chat", "revision": 0}
    status, _, body = _call_wsgi(app, "/v1/ui/targets/add", method="POST", data=payload)
    assert status == 403 and json.loads(body)["error"] == "invalid_csrf"

    status, _, body = _call_wsgi(
        app, "/v1/ui/targets/add", method="POST", data=payload, csrf="wrong-token"
    )
    assert status == 403 and json.loads(body)["error"] == "invalid_csrf"

    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data=payload,
        csrf=host.csrf_token,
        origin="https://evil.example",
    )
    assert status == 403 and json.loads(body)["error"] == "forbidden_origin"

    # Also applies to delegated service_http write routes (/v1/schedule)
    status, _, _ = _call_wsgi(app, "/v1/schedule", method="PUT", data={"revision": 0, "enabled": True})
    assert status == 403


def test_variant_b_models_and_dynamic_adapter_binding_and_running_job_guard(tmp_path):
    svc_path = tmp_path / "live_service.sqlite"
    fake_models = lambda pinfo, key: [
        {"id": "gpt-5.4", "owned_by": "openai"},
        {"id": "claude-sonnet-5-6", "owned_by": "anthropic"},
    ]
    host = ui_server.UIHost(
        service_db=svc_path,
        ui_config=_sample_ui_config(),
        env_overrides={"ROUTAPI_KEY": "sk-test-live-key"},
        live_mode=True,
        models_fetcher=fake_models,
        enable_worker=False,
    )
    app = ui_server.create_ui_app(host)

    # 1. Fetch /models via UI endpoint
    status, _, body = _call_wsgi(app, "/v1/ui/models?provider=routapi")
    assert status == 200
    data = json.loads(body)
    assert [m["id"] for m in data["models"]] == ["gpt-5.4", "claude-sonnet-5-6"]
    assert data["models"][0]["openrouter_model"] == "openai/gpt-5.4"
    assert data["models"][0]["configured_apis"] == []

    # 2. Add checked models (Variant B) -> dynamically binds ProviderAdapter in adapter mode
    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data={"provider": "routapi", "models": ["gpt-5.4"], "api": "chat", "revision": 0},
        csrf=host.csrf_token,
        origin="http://127.0.0.1:8787",
    )
    assert status == 200
    added = json.loads(body)
    assert added["paused_by_configure"] is True
    assert len(added["added"]) == 1
    tid = added["added"][0]["id"]
    assert added["settings"]["revision"] == 1
    assert added["settings"]["enabled"] is False
    assert ("routapi", tid, "gpt-5.4", "chat") in host.service._adapters

    # Calling /models again marks gpt-5.4 as already configured on chat
    status, _, body = _call_wsgi(app, "/v1/ui/models?provider=routapi")
    models_after = {m["id"]: m for m in json.loads(body)["models"]}
    assert models_after["gpt-5.4"]["configured_apis"] == ["chat"]

    # Adding the same model again is idempotent (skipped, no extra revision bump)
    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data={"provider": "routapi", "models": ["gpt-5.4"], "api": "chat", "revision": 1},
        csrf=host.csrf_token,
    )
    assert status == 200
    assert json.loads(body)["added"] == []
    assert json.loads(body)["skipped"] == ["gpt-5.4"]

    # 3. RUNNING job guard: simulate an active RUNNING job in service.sqlite -> refuse configure!
    db = sqlite3.connect(svc_path)
    with db:
        db.execute(
            """INSERT INTO service_jobs(
                id, slot, revision, target, provider, model, api, kind, scheduled, expires,
                created, started, deadline, finished, status, reason, planned_calls, usd, calls, event
            ) VALUES (1, 'slot-run', 1, ?, 'routapi', 'gpt-5.4', 'chat', 'onboarding',
                      1700000000, 1700000900, 1700000000, 1700000010, 1700003610, NULL,
                      'RUNNING', NULL, 10, '0.01', NULL, '{}')""",
            (tid,),
        )
    db.close()

    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data={"provider": "routapi", "models": ["claude-sonnet-5-6"], "api": "chat", "revision": 1},
        csrf=host.csrf_token,
    )
    assert status == 409
    assert json.loads(body)["error"] == "job_running"


def test_offline_mode_blocks_real_models_and_simulation_end_to_end_tick_and_matrix(tmp_path):
    svc_path = tmp_path / "sim.sqlite"
    now = 1700000000
    host = ui_server.UIHost(
        service_db=svc_path,
        ui_config=_sample_ui_config(),
        live_mode=False,
        enable_worker=True,
        poll_seconds=60,
        clock=lambda: now,
    )
    app = ui_server.create_ui_app(host)

    # Offline mode without test fetcher refuses live /models calls
    status, _, body = _call_wsgi(app, "/v1/ui/models?provider=routapi")
    assert status == 409
    assert json.loads(body)["error"] == "live_mode_required"

    # Add a model in simulation mode
    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data={"provider": "routapi", "models": ["gpt-5.4"], "api": "chat", "revision": 0},
        csrf=host.csrf_token,
    )
    assert status == 200
    tid = json.loads(body)["added"][0]["id"]

    # Enable schedule via existing service_http route
    status, _, body = _call_wsgi(
        app,
        "/v1/schedule",
        method="PUT",
        data={"revision": 1, "enabled": True},
        csrf=host.csrf_token,
    )
    assert status == 200
    assert json.loads(body)["enabled"] is True

    # Enqueue onboarding via existing service_http route
    status, _, body = _call_wsgi(
        app,
        "/v1/onboarding",
        method="POST",
        data={"revision": 2, "target": tid},
        csrf=host.csrf_token,
    )
    assert status == 202

    # Trigger synchronous tick via UI endpoint and verify matrix & pair detail update
    status, _, body = _call_wsgi(
        app,
        "/v1/ui/tick",
        method="POST",
        data={"sync": True},
        csrf=host.csrf_token,
    )
    assert status == 202
    assert len(json.loads(body)["report"]["jobs"]) >= 1

    status, _, body = _call_wsgi(app, "/v1/ui/matrix")
    assert status == 200
    matrix = json.loads(body)
    assert matrix["summary"]["total"] == 1
    pair = matrix["pairs"][0]
    assert pair["overall"] == "OK"
    assert pair["dimensions"]["api"]["status"] == "OK"
    # First onboarding run is calibrating (needs 3 runs for STABLE), so quality is INCONCLUSIVE (learning) with 8/8 correct
    assert pair["dimensions"]["quality"]["status"] == "INCONCLUSIVE"
    assert pair["dimensions"]["quality"]["reason"] == "learning"
    assert pair["dimensions"]["quality"]["details"]["correct"] == 8

    status, _, body = _call_wsgi(app, f"/v1/ui/pair?id={pair['pair_id']}")
    assert status == 200
    assert len(json.loads(body)["api_rows"]) == 4

    # Single background worker starts and stops cleanly
    host.start()
    assert host.worker.running is True
    host.stop()
    assert host.worker.running is False


def test_parse_models_payload_supports_openai_and_gemini_and_cli_rejects_non_loopback():
    openai_models = ui_server._parse_models_payload({"data": [{"id": "gpt-5.4", "owned_by": "openai"}]})
    assert openai_models == [{"id": "gpt-5.4", "owned_by": "openai"}]

    gemini_models = ui_server._parse_models_payload(
        {"models": [{"name": "models/gemini-3.5-flash", "displayName": "Gemini 3.5 Flash"}]}
    )
    assert gemini_models == [{"id": "gemini-3.5-flash", "owned_by": "Gemini 3.5 Flash"}]

    from types import SimpleNamespace

    rc = ui_server.main(SimpleNamespace(host="0.0.0.0", port=8787))
    assert rc == 2


def test_ui_static_assets_serve_cleanly_and_avoid_innerhtml(tmp_path):
    host = ui_server.UIHost(service_db=tmp_path / "svc.sqlite", enable_worker=False)
    app = ui_server.create_ui_app(host)

    for route, mime in (
        ("/", "text/html"),
        ("/static/styles.css", "text/css"),
        ("/static/app.js", "application/javascript"),
    ):
        status, hdrs, body = _call_wsgi(app, route)
        assert status == 200
        assert hdrs["Content-Type"].startswith(mime)
        assert len(body) > 100

    # Enforce XSS safety: no innerHTML usage in UI script
    app_js = (Path(__file__).resolve().parent.parent / "kya" / "ui_static" / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in app_js


def test_api_base_urls_routing_detector_wiring_and_threaded_server(tmp_path):
    cfg = {
        "format": "kya.ui/1",
        "providers": {
            "linkmodel": {
                "base_url": "https://api.linkmodel.ai/v1",
                "api_base_urls": {"gemini": "https://api.linkmodel.ai/v1beta"},
                "key_env": "LINKMODEL_KEY",
                "auth": "bearer",
                "apis": ["chat", "gemini"],
            }
        },
    }
    fake_detector = object()
    host = ui_server.UIHost(
        service_db=tmp_path / "live.sqlite",
        ui_config=cfg,
        env_overrides={"LINKMODEL_KEY": "sk-test-key"},
        live_mode=True,
        detector=fake_detector,
        enable_worker=False,
    )
    app = ui_server.create_ui_app(host)

    status, _, body = _call_wsgi(app, "/v1/ui/status")
    assert status == 200
    st = json.loads(body)
    assert st["service_available"] is True
    assert st["dubias_available"] is True

    # Add one chat model and one gemini model -> verify separate base URLs and detector propagation
    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data={"provider": "linkmodel", "models": ["gpt-5.4"], "api": "chat", "revision": 0},
        csrf=host.csrf_token,
    )
    assert status == 200
    chat_tid = json.loads(body)["added"][0]["id"]

    status, _, body = _call_wsgi(
        app,
        "/v1/ui/targets/add",
        method="POST",
        data={"provider": "linkmodel", "models": ["gemini-3.5-flash-lite"], "api": "gemini", "revision": 1},
        csrf=host.csrf_token,
    )
    assert status == 200
    gem_tid = json.loads(body)["added"][0]["id"]

    chat_adapter = host.service._adapters[("linkmodel", chat_tid, "gpt-5.4", "chat")]
    gem_adapter = host.service._adapters[("linkmodel", gem_tid, "gemini-3.5-flash-lite", "gemini")]
    assert chat_adapter._endpoint.path == "/v1/chat/completions"
    assert gem_adapter._endpoint.path == "/v1beta"
    assert isinstance(chat_adapter.detector, ui_server._CanonicalDetector)
    assert isinstance(gem_adapter.detector, ui_server._CanonicalDetector)
    assert chat_adapter.detector is not gem_adapter.detector
    assert issubclass(ui_server._ThreadedWSGIServer, ui_server.ThreadingMixIn)


def test_canonical_detector_strips_gateway_prefix_without_mutating_inner():
    class _StrictInner:
        built_at = "2026-12-22"
        bank_sha256 = "abc"
        models = {"gpt-5.6-luna", "claude-sonnet-4.6"}

        def supports(self, m):
            return m in self.models or (m == "claude-sonnet-4-6")

        def bank_model(self, m):
            if m == "claude-sonnet-4-6":
                return "claude-sonnet-4.6"
            if m in self.models:
                return m
            raise ValueError("no match")

        def challenges(self):
            return ["p1", "p2", "p3"]

        def analyze(self, outputs, *, tag, model):
            return {"tag": tag, "model": self.bank_model(model), "decision": "scored"}

    wrapped = ui_server._CanonicalDetector(_StrictInner())
    assert wrapped.supports("openai/gpt-5.6-luna") is True
    assert wrapped.bank_model("openai/gpt-5.6-luna") == "gpt-5.6-luna"
    assert wrapped.supports("anthropic/claude-sonnet-4-6") is True
    assert wrapped.bank_model("anthropic/claude-sonnet-4-6") == "claude-sonnet-4.6"
    assert wrapped.analyze(["a", "b", "c"], tag="t1", model="anthropic/claude-sonnet-4-6")["model"] == "claude-sonnet-4.6"


def test_claude_55_56_chat_catalog_and_ui_target_case_filtering(tmp_path):
    from kya import catalog, core, extended

    cat = catalog.load_catalog()
    ext = extended.profile("extended")
    for model_id in ("claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-5", "claude-sonnet-5-6"):
        # Native chat without gateway_chat skips all as excluded/native_chat
        native_alloc = cat.allocation(core.Target("n", "chat", model_id, gateway_chat=False), ext)[0]
        assert not native_alloc["run"]
        assert native_alloc["skip"]["text.json"] == "excluded/native_chat"

        # Gateway chat skips all 7 forced scenarios + reasoning_off, keeps auto/no_tool/dialogue/reasoning
        gw_alloc = cat.allocation(core.Target("g", "chat", model_id, gateway_chat=True), ext)[0]
        for forced_case in ("tool.json", "tool.sse", "required.json", "parallel.json", "parallel.sse", "refs.json", "refs.sse"):
            assert gw_alloc["skip"][forced_case] == "excluded/forced"
        assert gw_alloc["skip"]["reasoning_off.json"] == "excluded/reasoning_off"
        assert gw_alloc["skip"]["reasoning_off.sse"] == "excluded/reasoning_off"
        assert {"text.json", "text.sse", "auto.json", "no_tool.json", "dialogue.json", "reasoning.json"} <= set(gw_alloc["run"])

    # Prefix-stripped filtering via filter_cases_for_model replaces excluded forced tools with auto.json
    filtered_default = ui_server.filter_cases_for_model(
        "anthropic/claude-sonnet-5-6", "chat", ["text.json", "text.sse", "tool.json", "tool.sse"]
    )
    assert filtered_default == ["text.json", "text.sse", "auto.json"]

    # Models supporting forced tools keep default_cases intact
    assert ui_server.filter_cases_for_model(
        "openai/gpt-5.4", "chat", ["text.json", "text.sse", "tool.json", "tool.sse"]
    ) == ["text.json", "text.sse", "tool.json", "tool.sse"]

    # End-to-end add_targets applies catalog filtering for prefixed Claude 5.6 when cases omitted,
    # and respects explicit cases override when provided.
    svc_db = tmp_path / "svc.sqlite"
    host = ui_server.UIHost(service_db=svc_db, ui_config=_sample_ui_config(), live_mode=False)
    res = host.add_targets(
        {
            "provider": "requesty",
            "models": ["anthropic/claude-sonnet-5-6"],
            "api": "chat",
            "revision": 0,
        }
    )
    added_row = res["settings"]["settings"]["targets"][0]
    assert added_row["cases"] == ["text.json", "text.sse", "auto.json"]

    res2 = host.add_targets(
        {
            "provider": "requesty",
            "models": ["anthropic/claude-opus-5-6"],
            "api": "chat",
            "cases": ["text.json", "tool.json"],
            "revision": 1,
        }
    )
    explicit_row = res2["settings"]["settings"]["targets"][1]
    assert explicit_row["cases"] == ["text.json", "tool.json"]

