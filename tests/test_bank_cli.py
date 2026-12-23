"""Exercise the real CLI and live report writer with an offline transport."""

import json
import socket
from datetime import datetime, timedelta, timezone
from itertools import count

import pytest

from kya import demo, live
from kya.__main__ import load, main


@pytest.fixture
def reports(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: pytest.fail("network"))

    def offline(req, endpoint, *_):
        reply = demo.transport(req)
        if reply.status == 200:
            endpoint.observations["api"].observe({}, b"{}")
        return reply

    monkeypatch.setattr(live, "_post", offline)
    monkeypatch.setattr(live, "_key", lambda *_: "fixture")
    start = datetime.now(timezone.utc) - timedelta(days=2)
    ids = count()

    def create(tag=None, n=3, *, api="chat", model="gpt-4.1-mini"):
        args = ["live", "--api", api, "--model", model, "--json", "--send"]
        if tag:
            args.extend(["--base-url", "https://gateway.example/v1", "--route-tag", tag])
        files = []
        for _ in range(n):
            i = next(ids)
            assert main(args) == 0
            doc = json.loads(capsys.readouterr().out)
            doc["run"]["at"] = (start + timedelta(seconds=i)).isoformat()
            doc["extra"] = "private-body"
            path = tmp_path / f"report-{i}.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            files.append(str(path))
        return files

    return create


def test_bedrock_messages_control(reports, tmp_path):
    controls = reports("cloud", api="messages", model="model-a")
    path = str(tmp_path / "bank.json")
    cmd = ["bank", "build", "--report", *controls, "--platform", "bedrock", "--out", path]
    assert main(cmd) == 2
    assert main([*cmd, "--gateway-control", "--upstream-api", "messages"]) == 0
    (entry,) = load(path)["entries"]
    assert entry["source"] == "gateway" and entry["platform"] == "bedrock"
    assert entry["api"] == entry["upstream_api"] == "messages"


def test_build_extend_list_and_compare_all_platforms(reports, tmp_path, capsys):
    direct, controls, candidates = reports(), reports("control"), reports("unknown", 2)
    first = str(tmp_path / "direct.json")
    bank = str(tmp_path / "copy" / "bank.json")
    cmd = ["bank", "build", "--report", direct[0], "--report", *direct[1:], "--out", first]
    assert main(cmd) == 0
    assert "1" in capsys.readouterr().out
    assert main(cmd) == 2
    source = ["--gateway-control", "--platform", "azure", "--upstream-api", "responses"]
    extend = ["bank", "build", "--report", *controls, *source, "--extend", first, "--out", bank]
    assert main(extend) == 0
    assert len(load(first)["entries"]) == 1
    assert "private-body" not in json.dumps(load(bank))
    assert "2" in capsys.readouterr().out
    assert main(["bank", "list", "--bank", bank, "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert {(r["platform"], r["api"], r["upstream_api"]) for r in listing["entries"]} == {
        ("openai", "chat", "chat"),
        ("azure", "chat", "responses"),
    }
    assert "route_hash" not in str(listing)
    assert main(["bank", "list", "--bank", bank]) == 0
    assert "| azure |" in capsys.readouterr().out

    cmd = ["bank", "compare", "--bank", bank, "--report", candidates[0]]
    assert main([*cmd, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "MATCH" and result["matches"] == ["openai"]
    assert {r["status"] for r in result["results"]} == {"VERIFY_ROUTES", "MATCH"}
    result_path = tmp_path / "comparison.json"
    verified = [*cmd, "--report", candidates[1], "--routes-verified"]
    assert main([*verified, "--json", "--out", str(result_path)]) == 0
    assert not capsys.readouterr().out
    result = load(result_path)
    assert result["status"] == "MULTIPLE_MATCHES" and result["runs"] == 2
    assert set(result["matches"]) == {"openai", "azure"} and result["platform"] == "unknown"
    assert main([*verified, "--max-age-days", "1"]) == 1
    assert "STALE" in capsys.readouterr().out
    assert main([*verified, "--max-age-days", "0"]) == 2
    assert main([*cmd, "--out", str(result_path)]) == 2
    assert load(result_path) == result


def test_import_and_replace_baseline_only_in_a_copy(reports, tmp_path):
    ref, first, updated = (str(tmp_path / name) for name in ("ref", "first", "updated"))
    before, after = reports(), reports()
    assert main(["baseline", "--report", *before, "--out", ref]) == 0
    cmd = ["bank", "build", "--baseline", ref]
    assert main([*cmd, "--gateway-control", "--out", first]) == 2
    assert main([*cmd, "--replace", "--out", first]) == 2
    assert main([*cmd, "--out", first]) == 0
    original = load(first)
    patch = ["bank", "build", "--report", *after, "--extend", first, "--out", updated]
    assert main(patch) == 2
    assert main([*patch, "--replace"]) == 0
    replacement = load(updated)["entries"]
    assert load(first) == original and len(replacement) == 1
    assert replacement[0]["runs"] != original["entries"][0]["runs"]


def test_cli_rejects_bad_sources_and_hides_input(tmp_path, capsys):
    path = tmp_path / "private-path"
    cmd = ["bank", "list", "--bank", str(path)]
    assert main(cmd) == 2
    for raw in (b'{"x":"private-body","x":1}', b'["private-body"]', b'{"x":"private-body"}'):
        path.write_bytes(raw)
        assert main(cmd) == 2
    for flags in (["--platform", "unknown"], ["--baseline", "private-path"]):
        with pytest.raises(SystemExit) as exc:
            main(["bank", "build", "--report", "private-path", *flags, "--out", "private-output"])
        assert exc.value.code == 2
    out = capsys.readouterr()
    assert not out.out and out.err and "private-" not in out.err


def test_global_input_limits_include_bank_before_loading(tmp_path, monkeypatch):
    path = tmp_path / "data"
    path.write_bytes(b"{}")
    cmd = ["bank", "compare", "--bank", str(path), "--report"]
    monkeypatch.setattr("kya.__main__.load", lambda _: pytest.fail("must reject before parsing"))
    assert main([*cmd, *[str(path)] * 500]) == 2
    with path.open("ab") as file:
        file.truncate(16 * 1024 * 1024)
    assert main([*cmd, *[str(path)] * 4]) == 2
