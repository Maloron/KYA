import json

import pytest

from kya import Reply, baseline, dubias, fingerprint_api, live
from kya import fingerprint_flow as flow
from kya.__main__ import main
from kya.fingerprint import DetectorError


class Fake:
    built_at = "2026-01-01T00:00:00Z"
    bank_sha256 = "7" * 64
    available = True
    broken = False

    def supports(self, model):
        return self.available

    def bank_model(self, model):
        return model

    def challenges(self):
        return ["probe-a", "probe-b", "probe-c"]

    def analyze(self, outputs, *, tag, model):
        assert len(outputs) == 3 and all(x == "private sample" for x in outputs)
        if self.broken:
            raise DetectorError("detector offline")
        return {
            "decision": "scored",
            "top": "other",
            "model": model,
            "tag": tag,
            "used": 3,
            "rank": 2,
            "confidence": 0.65,
        }


@pytest.fixture
def spy(monkeypatch):
    det = Fake()
    det.calls = []
    det.http = 200
    det.code = 200
    monkeypatch.setattr(flow, "Detector", lambda root: det)
    monkeypatch.setattr(live, "_key", lambda env, host: "secret-" + env)

    def ask(target, endpoint, key, prompt, max_tokens):
        det.calls.append((target.name, prompt, max_tokens))
        if det.http == 200:
            endpoint.observations["fingerprint"].observe({}, b"{}")
        return det.http, "private sample" if det.http == 200 else ""

    def post(req, ep, key, cap):
        det.calls.append((req.target.name, req.scenario, cap))
        if det.code == 200:
            ep.observations["api"].observe({}, b"{}")
        data = {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "KYA_OK"}}]
        }
        return Reply(det.code, "application/json", json.dumps(data).encode())

    monkeypatch.setattr(fingerprint_api, "ask", ask)
    monkeypatch.setattr(live, "_post", post)
    return det


def cli(*args):
    return main(
        ["live", "--model", "gpt-5.4", "--api", "chat", "--dubias-root", "fixture-sdk", "--json", *args]
    )


def output(capsys):
    text = capsys.readouterr().out
    for secret in ("secret-", "private sample", "probe-a", "fixture-sdk", "https://", "KYA_OK"):
        assert secret not in text
    return json.loads(text)


GATEWAY = ("--base-url", "https://api.example/v1", "--route-tag", "lab")


@pytest.mark.parametrize("extra", [(), ("--fingerprint-only",)])
def test_identity_reads_real_cli_format_without_new_calls(spy, capsys, tmp_path, extra):
    files = []
    for i in range(3):
        path = str(tmp_path / f"report-{i}.json")
        assert cli(*GATEWAY, *extra, "--send", "--max-calls", "4", "--out", path) == 0
        files.append(path)
    calls = len(spy.calls)
    assert main(["identity", "--report", *files, "--json"]) == 0
    result = output(capsys)
    assert result["verdict"] == "REPEATED_SIGNAL" and result["bank_binding"] == "sha256"
    assert result["alternatives"] == {"other": 3}
    assert main(["identity", "--report", files[0], "--report", *files[1:], "--json"]) == 0
    assert output(capsys) == result
    for extra_flag in ("--control", "--dubias"):
        with pytest.raises(SystemExit) as exc:
            main(["identity", "--report", *files, extra_flag, "unused"])
        assert exc.value.code == 2
    assert main(["identity", "--report", *files]) == 0
    assert "REPEATED_SIGNAL" in capsys.readouterr().out
    assert main(["identity", "--report", *files, files[0]]) == 2
    assert len(spy.calls) == calls


def test_plan_and_limit(spy, capsys):
    assert cli(*GATEWAY, "--compare") == 0
    data = output(capsys)
    assert data["plan"]["max_calls"] == 8 and data["plan"]["fingerprint"]["max_calls"] == 6
    assert cli(*GATEWAY, "--compare", "--max-calls", "7", "--send") == 2
    assert not spy.calls


def test_identity_rejects_mixed_auth_without_changing_the_route_hash(spy, capsys):
    from kya import identity

    reports = []
    for mode in ("native", "bearer", "native"):
        assert (
            main(
                [
                    "live",
                    "--api",
                    "messages",
                    "--model",
                    "sample-model",
                    *GATEWAY,
                    "--gateway-auth",
                    mode,
                    "--dubias-root",
                    "fixture-sdk",
                    "--fingerprint-only",
                    "--send",
                    "--max-calls",
                    "3",
                    "--json",
                ]
            )
            == 0
        )
        data = output(capsys)
        assert data["plan"]["fingerprint"]["auth_mode"] == mode
        reports.append(data)
    assert len({doc["run"]["route_hash"] for doc in reports}) == 1
    with pytest.raises(ValueError, match="авторизации"):
        identity.summarize(reports)
    reports[1]["plan"]["fingerprint"].pop("auth_mode")
    with pytest.raises(ValueError):
        identity.summarize(reports)


def test_compare_uses_same_three_challenges_and_imports(spy, capsys):
    assert cli(*GATEWAY, "--compare", "--fingerprint-only", "--max-calls", "6", "--send") == 0
    data = output(capsys)
    assert data["calls"] == 6 and not data["rows"]
    assert [row["tag"] for row in data["scores"]] == ["reference", "lab"]
    assert [s for _, s, _ in spy.calls] == spy.challenges() * 2
    summary = dubias.summarize(data, ("reference",))
    assert summary["scored"] == 2 and summary["top1"] == 0 and summary["rows"][0]["top"] == "other"
    with pytest.raises(ValueError):
        baseline.build([data] * 3, gateway_control=True)


def test_combined_preserves_contract(spy, capsys):
    runs = []
    for _ in range(3):
        assert cli(*GATEWAY, "--send", "--max-calls", "4", "--max-tokens", "1800") == 0
        data = output(capsys)
        assert data["plan"]["max_calls"] == data["calls"] == 4
        assert data["scores"][0]["rank"] == 2 and data["rows"][0]["status"] == "PASS"
        runs.append(data)
    assert all(cap == 1800 for _, _, cap in spy.calls)
    assert baseline.build(runs, gateway_control=True)["scenarios"]["text.json"]["confirmed"]


def test_no_matching_reference(spy, capsys):
    spy.available = False
    assert cli("--fingerprint-only") == 0
    assert output(capsys)["plan"]["max_calls"] == 0
    assert cli("--fingerprint-only", "--send", "--max-calls", "3") == 2
    assert not spy.calls
    assert cli("--send") == 0
    result = output(capsys)
    assert result["calls"] == 1 and not result["plan"]["fingerprint"]["available"]
    assert "scores" not in result
    assert dubias.summarize(result)["no_reference"] is True


@pytest.mark.parametrize("code", [0, 401, 429, 503])
def test_abort_partial(spy, capsys, code):
    spy.http = code
    assert cli("--send", "--fingerprint-only", "--max-calls", "3") == 1
    data = output(capsys)
    assert data["calls"] == len(spy.calls) == 1
    assert dubias.summarize(data)["scored"] == 0
    assert data["scores"][0]["statuses"] == [code or None]


def test_stopped_target_no_additional_spend(spy, capsys):
    spy.code = 429
    assert cli("--send", "--max-calls", "4") == 1
    d = output(capsys)
    assert len(spy.calls) == d["calls"] == 1 and d["fingerprint_skipped"] == ["reference"]
    summary = dubias.summarize(d)
    assert summary["skipped"] == ["reference"] and summary["series"] == 0


def test_stopped_candidate_is_visible_in_import(spy, capsys, monkeypatch):
    post = live._post

    def reject_gateway(req, endpoint, key, cap):
        if req.target.name == "candidate":
            return Reply(429, "application/json", b"{}")
        return post(req, endpoint, key, cap)

    monkeypatch.setattr(live, "_post", reject_gateway)
    assert cli(*GATEWAY, "--compare", "--send", "--max-calls", "8") == 1
    data = output(capsys)
    assert data["calls"] == 5
    assert dubias.summarize(data)["skipped"] == ["lab"]
    assert [s["tag"] for s in data["scores"]] == ["reference"]


def test_no_implicit_dubias_when_all_checks_excluded(spy):
    assert cli("--matrix", "--model", "unknown", "--send", "--max-calls", "3") == 2
    assert cli("--base-url", "https://example.test", "--route-tag", "reference") == 2
    assert not spy.calls


def test_gateway_probe_does_not_contact_skipped_native_api_for_dubias(spy, capsys):
    reports = []
    for _ in range(3):
        assert (
            cli(
                *GATEWAY,
                "--compare",
                "--model",
                "gpt-5.4-pro",
                "--matrix",
                "--gateway-chat",
                "--send",
                "--max-calls",
                "4",
            )
            == 0
        )
        data = output(capsys)
        assert data["plan"]["fingerprint"]["max_calls"] == 3 and data["calls"] == 4
        assert dubias.summarize(data, ("lab",))["scored"] == 1
        reports.append(data)
    assert len(spy.calls) == 12 and {name for name, *_ in spy.calls} == {"candidate"}
    assert baseline.build(reports, gateway_control=True)["scenarios"]["text.json"]["confirmed"]
    with pytest.raises(ValueError):
        baseline.build(reports)


def test_scorer_outage_keeps_api_report(spy, capsys):
    spy.broken = True
    assert cli("--send", "--max-calls", "4") == 1
    data = output(capsys)
    assert data["rows"][0]["status"] == "PASS"
    assert data["scores"][0]["reason"] == "detector_error"
    assert data["calls"] == 4


def test_ambiguous_request_fails_before_network(spy):
    assert cli(*GATEWAY, "--fingerprint-only", "--matrix", "--send", "--max-calls", "4") == 2
    assert cli("--compare", "--base-url", "https://example.test", "--route-tag", "reference") == 2
    assert main(["live", "--api", "chat", "--model", "example", "--fingerprint-only", "--send"]) == 2
    assert not spy.calls


def test_missing_bank_model_with_named_control(spy, capsys):
    spy.available = False
    assert cli(*GATEWAY, "--compare", "--send", "--max-calls", "2") == 0
    data = output(capsys)
    assert dubias.summarize(data, ("reference", "lab"))["no_reference"]
    with pytest.raises(ValueError):
        dubias.summarize(data, ("unknown",))


@pytest.mark.parametrize(
    "override",
    [
        {"statuses": [429, 429, 429]},
        {"statuses": [200]},
        {"model": "other"},
        {"tag": "reference"},
    ],
)
def test_inconsistent_live_score_is_not_imported(spy, capsys, override):
    assert cli(*GATEWAY, "--send", "--fingerprint-only", "--max-calls", "3") == 0
    data = output(capsys)
    data["scores"][0].update(override)
    with pytest.raises(ValueError):
        dubias.summarize(data)


@pytest.mark.parametrize("path", ["", "  ", "https://example.test", "//example.test/share"])
def test_invalid_root_not_executed(monkeypatch, path):
    monkeypatch.setattr("kya.fingerprint._call", lambda *a, **k: pytest.fail("unexpected SDK"))
    assert cli("--dubias-root", path) == 2


def test_uncalibrated_score_has_no_scope(spy, monkeypatch):
    analyze = spy.analyze
    monkeypatch.setattr(spy, "analyze", lambda *a, **k: dict(analyze(*a, **k), confidence=None))
    sample = flow.series(
        spy, spy.challenges(), model="m", tag="test", ask=lambda p: (200, "private sample")
    )
    assert sample["confidence"] is None and sample["confidenceScope"] is None
    with pytest.raises(ValueError):
        dubias.summarize({"scores": [dict(sample, statuses=[429])]})
