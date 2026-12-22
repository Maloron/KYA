"""Dry-run ingestion of synthetic public metadata. No service credentials or network."""

import argparse
import hashlib
import json

import pytest

from kya import catalog, sync

DAY = "2026-03-10"


def model(provider="openai", **extra):
    return {"litellm_provider": provider, "mode": "chat", **extra}


def base():
    def manual(name):
        return {
            "id": name,
            "api": "chat",
            "as_of": DAY,
            "source": "manual",
            "mode": "none",
            "check": ["text", "usage"],
            "exclude": ["image"],
        }

    return catalog.Catalog.read(
        {"format": catalog.FORMAT, "models": [manual("gpt-existing"), manual("gpt-absent")]}
    )


def cli(*args):
    parser = argparse.ArgumentParser()
    sync.register(parser.add_subparsers())
    return sync.main(parser.parse_args(["sync", *map(str, args)]))


def test_draft_projects_only_exact_native_pairs_and_preserves_every_original_rule():
    raw = json.dumps(
        {
            "gpt-existing": model(
                supported_endpoints=["/v1/responses", "/v1/chat/completions"], supports_vision=True
            ),
            "gpt-new": model(
                mode="responses", supports_reasoning=True, supports_none_reasoning_effort=True
            ),
            "claude-new": model(
                "anthropic",
                supports_reasoning=True,
                supports_adaptive_thinking=True,
                thinking_always_on=True,
            ),
            "gemini/gemini-new": model("gemini", supports_native_streaming=True),
            "gemini-new": model("vertex_ai", supports_vision=True),
            "alias/claude-new": model("anthropic"),
            "custom": model("other"),
            "gpt-odd": model("anthropic"),
            "claude-wrong": model("openai"),
        }
    ).encode()
    original = base()
    candidate, report = sync.review(original, raw, as_of=DAY)
    entries = {(r.id, r.api): r for r in candidate.entries}
    assert [entries[(e.id, e.api)] for e in original.entries] == list(original.entries)
    assert len(entries) == 6 and len(report["added"]) == 4
    assert entries["gpt-new", "responses"].mode == "effort"
    assert entries["claude-new", "messages"].mode == "adaptive"
    assert entries["claude-new", "messages"].exclude == {"reasoning_off"}
    assert entries["gemini-new", "gemini"].check == {"text", "stream"}
    assert entries["gpt-existing", "responses"].check == {"text", "image"}
    assert report["missing"] == [{"id": "gpt-absent", "api": "chat"}]
    (changed,) = report["changed"]
    assert changed["id"] == "gpt-existing" and changed["api"] == "chat"
    assert changed["fields"]["image"] == {"before": "exclude", "after": "check"}
    assert "usage" not in changed["fields"]
    assert report["snapshot_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["catalog_before"] == original.revision and report["catalog_after"] == candidate.revision


def test_repeated_sync_ignores_prices_download_dates_and_order():
    raw = json.dumps({"gpt-test": model(cost=123), "claude-new": model("anthropic")}).encode()
    other = json.dumps({"claude-new": model("anthropic"), "gpt-test": model(cost=321)}).encode()
    first, a = sync.review(base(), raw, as_of=DAY)
    _, b = sync.review(base(), other, as_of="2026-04-15")
    assert a["changes_sha256"] == b["changes_sha256"] and a["snapshot_sha256"] != b["snapshot_sha256"]
    repeated, review = sync.review(first, other, as_of="2026-04-15")
    assert repeated.export() == first.export()
    assert review["added"] == review["changed"] == []
    with pytest.raises(ValueError):
        sync.review(first, raw, as_of="2025-01-01")


def test_source_flag_disappearance_and_custom_targets_are_distinct():
    doc = base().document()
    doc["models"][0].update(id="gemini-test", api="chat")
    doc["models"][1].update(source="litellm", id="gpt-known")
    original = catalog.Catalog.read(doc)
    draft, report = sync.review(original, json.dumps({"gpt-known": model()}).encode(), as_of=DAY)
    assert draft == original
    assert report["missing"] == []  # Chat alias has no native Google record to watch.
    (changed,) = report["changed"]
    assert changed["fields"]["image"] == {"before": "exclude", "after": "unknown"}


def test_suspect_records_and_irrelevant_modalities_do_not_enter_draft_or_report():
    raw = json.dumps(
        {
            "gpt-new": model(supports_function_calling=True, instructions="discard"),
            "gpt-bad": model(supports_native_streaming="discard"),
            "gpt-sk-discard": model(),
            "gpt-wrong-modalities": model(supported_modalities=["audio"]),
            "gpt-old": model(deprecation_date=DAY),
            "gpt-latest": model(),
            "gpt-malformed": model(deprecation_date={}),
            "gpt-voice": model(mode="realtime", supported_endpoints=["/v1/chat/completions"]),
            "gpt-audio-preview": model(),
            "gpt-search-api": model(),
            "claude-bad": model("anthropic", supported_endpoints=["/v1/responses"]),
            "gemini/gemini-gemma-test": model("gemini"),
            "gemini/gemini-3.5-flash": model("gemini"),
            "gemini/gemini-3.7-flash": model("gemini"),
            "gemini/gemini-another": model("gemini", supported_endpoints=["/v1/realtime"]),
            "gemini/gemini-limited": model("gemini", supported_endpoints=["/v1beta/interactions"]),
        }
    ).encode()
    candidate, report = sync.review(base(), raw, as_of=DAY)
    assert len(report["added"]) == 1 and report["added"][0]["id"] == "gpt-new"
    assert sum(report["rejected"].values()) == 15
    assert "discard" not in candidate.export() + str(report)
    assert candidate.entries[-1].check == {"text", "tools"}


@pytest.mark.parametrize("bad", [b"{}", b"[]", b'{"a":1,"a":2}', b'{"x":{"litellm_provider":"other"}}'])
def test_bad_input_never_writes_a_candidate(bad, tmp_path):
    source, dest = tmp_path / "source", tmp_path / "draft"
    source.write_bytes(bad)
    assert cli("--litellm", source, "--as-of", DAY, "--out", dest) == 2
    assert not dest.exists()


def test_cli_local_is_offline_and_never_overwrites(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sync, "_fetch", lambda: pytest.fail("unexpected fetch"))
    source, dest = tmp_path / "source", tmp_path / "draft"
    source.write_text(json.dumps({"fetched": DAY, "data": {"gpt-test": model()}}), encoding="utf-8")
    assert cli("--litellm", source, "--out", dest, "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["as_of"] == DAY and report["catalog_after"] == catalog.load_catalog(dest).revision
    assert cli("--fetch", "--out", dest) == 2
    assert cli("--litellm", source, "--out", source) == 2
    assert cli("--fetch", "--out", tmp_path / "other", "--as-of", DAY) == 2


@pytest.mark.parametrize("status", [200, 302, 401, 503])
def test_fetch_uses_one_fixed_public_https_request_and_no_auth(status, tmp_path, monkeypatch):
    calls = []

    class Stub:
        def __init__(self, host, timeout):
            assert host == "raw.githubusercontent.com" and timeout > 0
            self.status = status

        def request(self, method, path):
            calls.append((method, path))

        def getresponse(self):
            return self

        def read(self, limit):
            assert status == 200 and limit == sync._MAX + 1
            return json.dumps({"claude-new": model("anthropic")}).encode()

        def close(self):
            self.closed = True

    monkeypatch.setattr(sync.http.client, "HTTPSConnection", Stub)
    target = tmp_path / "out"
    assert cli("--fetch", "--out", target) == (0 if status == 200 else 2)
    assert calls == [("GET", "/BerriAI/litellm/main/model_prices_and_context_window.json")]
    assert target.exists() == (status == 200)


def test_too_large_input_is_rejected_before_parsing(monkeypatch):
    monkeypatch.setattr(sync, "_MAX", 7)
    with pytest.raises(ValueError, match="too large"):
        sync.review(base(), b"not-json", as_of=DAY)
