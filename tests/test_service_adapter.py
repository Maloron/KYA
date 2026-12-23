"""No host resolver or socket is used when configuring the UI backend."""

import json

import pytest

from kya import core, demo, live
from kya.service_adapter import ProviderAdapter
from kya.service_checks import DispatchCancelled


def test_missing_credentials_do_not_dispatch(monkeypatch):
    def missing():
        raise RuntimeError("unavailable")

    monkeypatch.setattr(live, "_post", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    adapter = ProviderAdapter(target="route", api="chat", model="model", key_source=missing)
    with pytest.raises(DispatchCancelled):
        adapter.ask(adapter.target, "sample", max_tokens=42)


@pytest.mark.parametrize("api", ["messages", "responses", "gemini", "chat"])
@pytest.mark.parametrize("custom", [False, True])
def test_adapter_uses_bound_target_and_existing_encoders(monkeypatch, api, custom):
    resolved = []

    def source():
        resolved.append(True)
        return "fixture"

    def post(request, endpoint, key, cap, *, timeout, timing=None):
        assert timeout == 7 and key == "fixture"
        assert (endpoint.host == "vendor.example") == custom
        assert endpoint.model == ("other" if custom else "sample")
        if timing:
            assert cap == 256 and timing.include_usage == (api == "chat")
            timing.tokens = 23
            return demo.transport(request)
        assert cap == 2222 and request.scenario == "fingerprint.json"
        return core.Reply(200, "application/json", json.dumps(demo._text(api, "answer", False)))

    monkeypatch.setattr(live, "_post", post)
    model = "google/sample" if api == "gemini" else "sample"
    adapter = ProviderAdapter(
        target="route",
        model=model,
        api=api,
        key_source=source,
        timeout_sec=7,
        **({"base_url": "https://vendor.example/v1", "provider_model": "other"} if custom else {}),
    )
    assert not resolved
    with pytest.raises(ValueError):
        adapter.ask(core.Target("different", api, model), "challenge", max_tokens=42)
    assert not resolved
    response = adapter.send(core.Request(adapter.target, "text.sse", 1, True, {}), max_tokens=256)
    assert response.status == 200 and response.output_tokens == 23
    assert adapter.ask(adapter.target, "challenge", max_tokens=2222) == (200, "answer")
    assert len(resolved) == 2


@pytest.mark.parametrize(
    "url", ["http://example.test", "https://example.test?data=value", "https://a@b.test/v1"]
)
def test_adapter_binding_rejected_before_authorization(url):
    with pytest.raises(ValueError):
        ProviderAdapter(
            target="app", api="chat", model="model", base_url=url, key_source=lambda: pytest.fail()
        )
