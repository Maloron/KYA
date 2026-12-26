"""Unit tests for Stage 1 Layer 3 Dubias diagnostics (unscored_reason)."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kya import Target, demo, fingerprint_api, live
from kya import fingerprint_flow as flow
from kya.fingerprint import DetectorError


def _setup(api):
    target = Target("reference", api, "model-a")
    args = SimpleNamespace(
        api=api,
        model=target.model,
        base_url=None,
        gateway_model=None,
        gateway_auth="native",
    )
    return target, live._endpoint(args, False)


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_ask_diagnoses_truncated_max_tokens(monkeypatch, api):
    factory = Mock()
    monkeypatch.setattr(live.http.client, "HTTPSConnection", factory)
    resp = factory.return_value.getresponse.return_value
    resp.status = 200
    resp.getheader.return_value = "application/json"
    reply = demo._text(api, "secret sample text", False)
    if api == "chat":
        reply["choices"][0]["finish_reason"] = "length"
    elif api == "messages":
        reply["stop_reason"] = "max_tokens"
    elif api == "responses":
        reply["status"] = "incomplete"
    else:
        reply["candidates"][0]["finishReason"] = "MAX_TOKENS"
    resp.read.return_value = json.dumps(reply).encode()

    diag = {}
    status, text = fingerprint_api.ask(*_setup(api), "secret-key", "prompt", 2048, diagnostic=diag)
    assert (status, text) == (200, "")
    assert diag["unscored_reason"] == "truncated_max_tokens"


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_ask_diagnoses_empty_visible_text(monkeypatch, api):
    factory = Mock()
    monkeypatch.setattr(live.http.client, "HTTPSConnection", factory)
    resp = factory.return_value.getresponse.return_value
    resp.status = 200
    resp.getheader.return_value = "application/json"
    reply = demo._text(api, "   ", False)
    resp.read.return_value = json.dumps(reply).encode()

    diag = {}
    status, text = fingerprint_api.ask(*_setup(api), "secret-key", "prompt", 2048, diagnostic=diag)
    assert (status, text) == (200, "")
    assert diag["unscored_reason"] == "empty_visible_text"


@pytest.mark.parametrize(
    "status,mime,body,expected",
    [
        (503, "application/json", b"{}", "http_error"),
        (200, "text/html", b"<html>secret</html>", "wrong_content_type"),
        (200, "application/json", b"not-json-secret", "parse_error"),
        (200, "application/json", b'{"error":{"message":"secret"}}', "http_error"),
    ],
)
def test_ask_diagnoses_transport_mime_and_parse_errors(monkeypatch, status, mime, body, expected):
    factory = Mock()
    monkeypatch.setattr(live.http.client, "HTTPSConnection", factory)
    resp = factory.return_value.getresponse.return_value
    resp.status = status
    resp.getheader.return_value = mime
    resp.read.return_value = body

    diag = {}
    code, text = fingerprint_api.ask(*_setup("chat"), "secret-key", "prompt", 2048, diagnostic=diag)
    assert (code, text) == (status, "")
    assert diag["unscored_reason"] == expected


def test_series_preserves_unscored_reason_and_describe_hints_only_for_token_issues():
    class StubDetector:
        def bank_model(self, model):
            return model

        def analyze(self, samples, *, tag, model):
            if samples[0] == "raise":
                raise DetectorError("boom")
            return {"model": model, "tag": tag, "decision": "unscorable", "used": 2}

    det = StubDetector()
    r_trunc = flow.series(det, ["a", "b", "c"], model="gpt-5.4", tag="lab", ask=lambda p: (200, "", "truncated_max_tokens"))
    assert r_trunc["decision"] == "partial" and r_trunc["unscored_reason"] == "truncated_max_tokens"

    r_mime = flow.series(det, ["a", "b", "c"], model="gpt-5.4", tag="lab", ask=lambda p: (200, "", "wrong_content_type"))
    assert r_mime["decision"] == "partial" and r_mime["unscored_reason"] == "wrong_content_type"

    r_det = flow.series(det, ["a", "b", "c"], model="gpt-5.4", tag="lab", ask=lambda p: (200, "raise"))
    assert r_det["decision"] == "unscorable" and r_det["unscored_reason"] == "detector_error"

    r_unsc = flow.series(det, ["a", "b", "c"], model="gpt-5.4", tag="lab", ask=lambda p: (200, "ok"))
    assert r_unsc["decision"] == "unscorable" and r_unsc["unscored_reason"] == "unscorable"

    plan = {"fingerprint": {"available": True, "bank": "2026-01-01T00:00:00Z", "max_calls": 3, "max_tokens": 2048}}
    lines_trunc = "\n".join(flow.describe({"plan": plan, "scores": [r_trunc]}))
    assert "truncated_max_tokens" in lines_trunc and "--max-tokens" in lines_trunc

    lines_mime = "\n".join(flow.describe({"plan": plan, "scores": [r_mime]}))
    assert "wrong_content_type" in lines_mime and "--max-tokens" not in lines_mime
