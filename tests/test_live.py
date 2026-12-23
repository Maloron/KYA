"""Exercise the CLI against in-memory HTTPS responses, without external traffic."""

import getpass
import http.client
import io
import json
import os
import socket
import sys
import warnings
from types import SimpleNamespace

import pytest

from kya import Reply, demo, live
from kya.__main__ import main

BASE = "https://gateway.example/v1"
COMPARE = ("--compare", "--base-url", BASE)
BOTH = ("--case", "text.json", "--case", "text.sse")
AUTH = {
    "OPENAI_API_KEY": "fixture-openai",
    "ANTHROPIC_API_KEY": "fixture-anthropic",
    "GEMINI_API_KEY": "fixture-gemini",
    "KYA_GATEWAY_KEY": "fixture-gateway",
}
MODELS = {
    "chat": "gpt-4.1-mini",
    "responses": "gpt-4.1-mini",
    "messages": "claude-sonnet-4-5",
    "gemini": "gemini-2.5-flash",
}


def cli(*args, api="chat"):
    return main(["live", "--api", api, "--model", MODELS[api], *args])


def sanitized(text):
    for marker in (
        *AUTH.values(),
        "https://",
        "gateway.example",
        "private-body",
        "KYA_OK",
        "Reply with exactly",
    ):
        assert marker not in text


@pytest.fixture(autouse=True)
def wire(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network access or interactive input")

    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(getpass, "getpass", forbidden)
    monkeypatch.setattr("builtins.input", forbidden)
    for obj, name in (
        (socket, "getaddrinfo"),
        (socket, "create_connection"),
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
    ):
        monkeypatch.setattr(obj, name, forbidden)

    state = SimpleNamespace(calls=[], api="chat", status=200, error=False, suffix=False)

    class Connection:
        def __init__(self, host, port=None, **kwargs):
            self.host = host
            self.closed = False

        def request(self, method, url, body, headers):
            self.method, self.path, self.body = method, url, json.loads(body)
            self.headers = {k.lower(): v for k, v in headers.items()}
            state.calls.append(self)

        def getresponse(self):
            if state.error:
                raise OSError("private-body " + BASE + " " + AUTH["KYA_GATEWAY_KEY"])
            stream = self.body.get("stream") or "streamGenerateContent" in self.path
            result = demo._text(state.api, "KYA_OK", stream)
            raw = result["sse"] if stream else json.dumps(result)
            if state.suffix and self.host == "gateway.example":
                raw += "data: [DONE]\n\n"
            status = state.status if self.host == "gateway.example" else 200
            if status != 200:
                raw = '{"error":{"message":"private-body"}}'
            headers = {
                "content-type": "text/event-stream" if stream else "application/json",
                "location": "https://redirect.example/private-body",
            }
            return SimpleNamespace(
                status=status,
                headers=getattr(state, "gateway_headers", {}) if self.host == "gateway.example" else {},
                getheader=lambda name, default=None: headers.get(name.lower(), default),
                read=io.BytesIO(raw.encode()).read,
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    yield state
    for call in state.calls:
        assert call.closed
        assert all(value not in call.path + json.dumps(call.body) for value in AUTH.values())
    sanitized("".join(capsys.readouterr()))


def test_platform_is_local_and_clues_are_isolated_by_side(wire, capsys):
    os.environ.update(AUTH)
    wire.gateway_headers = {"Apim-Request-Id": "private-body", "X-Ms-Region": "private-body"}
    options = (*COMPARE, "--route-tag", "a", "--platform", "azure")
    assert cli(*options, "--max-calls", "2", "--send", "--json") == 0
    result = capsys.readouterr().out
    sanitized(result)
    data = json.loads(result)
    assert data["run"]["platform"] == "azure"
    assert data["hosting"]["candidate"]["api"] == {
        "http_200": 1,
        "signals": {"azure.headers": 1},
        "hint": "azure_possible",
    }
    assert data["hosting"]["reference"]["api"] == {"http_200": 1, "signals": {}, "hint": "unknown"}
    assert len(wire.calls) == 2 and wire.calls[0].body == wire.calls[1].body
    assert all("azure" not in json.dumps(c.headers) for c in wire.calls)
    wire.status = 400
    assert cli(*options, "--max-calls", "2", "--send", "--json") == 1
    assert json.loads(capsys.readouterr().out)["hosting"]["candidate"]["api"]["http_200"] == 0
    assert cli("--platform", "azure", "--send") == 2
    assert len(wire.calls) == 4


def test_default_is_an_offline_plan_without_credentials(wire, capsys):
    assert cli("--json") == 0
    output = capsys.readouterr()
    sanitized("".join(output))
    plan = json.loads(output.out)["plan"]
    assert plan["scenarios"] == {"text.json": 1}
    assert plan["max_calls"] == 1
    assert not wire.calls


@pytest.mark.parametrize(
    "model,case",
    [("gpt-5.3-codex", "text.json"), ("gpt-5.4-pro", "text.sse"), ("gpt-6-astra", "no_tool.json")],
)
def test_gateway_only_probe_needs_no_official_key_or_budget(wire, capsys, model, case):
    os.environ["KYA_GATEWAY_KEY"] = AUTH["KYA_GATEWAY_KEY"]
    options = (*COMPARE, "--model", model, "--matrix", "--case", case, "--gateway-model", "public-alias")
    assert cli(*options, "--send") == 2
    assert not wire.calls
    capsys.readouterr()
    assert cli(*options, "--gateway-chat", "--json", "--send") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["calls"] == result["plan"]["max_calls"] == len(wire.calls) == 1
    assert wire.calls[0].host == "gateway.example" and wire.calls[0].body["model"] == "public-alias"
    assert "reasoning_effort" not in wire.calls[0].body
    ref, gateway = result["rows"]
    assert ref["status"] == "SKIPPED" and not ref["http"]
    assert gateway["status"] == "PASS" and gateway["comparison"] == "NOT_COMPARABLE"


@pytest.mark.parametrize(
    "flags",
    [
        ("--matrix",),
        COMPARE,
        ("--matrix", "--base-url", "https://api.openai.com/v1"),
        ("--matrix", *COMPARE, "--api", "responses"),
    ],
)
def test_gateway_chat_needs_matrix_and_separate_chat_gateway(wire, flags):
    assert cli(*flags, "--gateway-chat") == 2
    assert not wire.calls


def test_matrix_compare_sends_matching_effort_and_keeps_default_mode(wire):
    os.environ.update(AUTH)
    options = (*COMPARE, "--model", "gpt-6-sol", "--case", "no_tool.sse", "--max-calls", "2", "--send")
    assert cli(*options, "--matrix") == 0
    assert cli(*options) == 0
    assert [r.body.get("reasoning_effort") for r in wire.calls] == ["none", "none", None, None]
    assert all(r.body["tool_choice"] == "none" for r in wire.calls)


@pytest.mark.parametrize("profile", ["basic", "extended"])
def test_comparison_plan_needs_no_key_or_confirmation(profile, wire, capsys, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert cli(*COMPARE, "--profile", profile, "--json") == 0
    output = capsys.readouterr()
    sanitized("".join(output))
    data = json.loads(output.out)
    assert data["sent"] is False and not wire.calls
    assert data["plan"]["max_calls"] == 2 * sum(data["plan"]["scenarios"].values()) >= 16
    assert {row["status"] for row in data["rows"]} == {"PLANNED"}


@pytest.mark.parametrize(
    "options",
    [
        BOTH,
        ("--case", "tool.json"),
        ("--case", "text.json", "--case", "text.json", "--max-calls", "2"),
        ("--max-calls", "0"),
        ("--max-tokens", "-1"),
        ("--profile", "basic"),
        ("--profile", "extended"),
        COMPARE,
        ("--compare", "--max-calls", "2"),
        ("--base-url", ""),
        ("--base-url", BASE, "--gateway-model", ""),
        ("--base-url", "http://gateway.example/v1"),
        ("--base-url", "https://user:private-body@gateway.example/v1"),
        ("--base-url", BASE + "?token=private-body"),
        ("--base-url", BASE + "#private-body"),
        ("--base-url", BASE + "/../private-body"),
    ],
)
def test_invalid_or_over_budget_sends_nothing(options, wire):
    os.environ.update(AUTH)
    assert cli("--send", *options) == 2
    assert not wire.calls


@pytest.mark.parametrize("flag", ["--api-key", "--max-calls"])
def test_parser_never_echoes_a_pasted_value(flag, wire, capsys):
    with pytest.raises(SystemExit) as exc:
        cli("--send", flag, "private-body")
    output = capsys.readouterr()
    assert exc.value.code == 2 and output.err and not wire.calls
    sanitized(output.err + output.out)


def test_unwritable_report_prevents_requests(wire, tmp_path):
    os.environ.update(AUTH)
    blocked = tmp_path / "file"
    blocked.touch()
    assert cli("--send", "--out", str(blocked / "report.json")) == 2
    assert not wire.calls


@pytest.mark.parametrize("compare", [False, True])
def test_missing_gateway_key_never_reuses_official_key(compare, wire):
    os.environ["OPENAI_API_KEY"] = AUTH["OPENAI_API_KEY"]
    options = ["--compare", "--max-calls", "2"] if compare else []
    assert cli("--base-url", BASE, "--send", *options) == 2
    assert not wire.calls


def test_comparison_refuses_a_shared_key(wire):
    os.environ["KYA_GATEWAY_KEY"] = os.environ["OPENAI_API_KEY"] = AUTH["OPENAI_API_KEY"]
    assert cli("--send", *COMPARE, "--max-calls", "2") == 2
    assert not wire.calls


@pytest.mark.parametrize(
    "api,host,path,header,value",
    [
        ("chat", "api.openai.com", "/v1/chat/completions", "authorization", "Bearer fixture-openai"),
        ("responses", "api.openai.com", "/v1/responses", "authorization", "Bearer fixture-openai"),
        ("messages", "api.anthropic.com", "/v1/messages", "x-api-key", "fixture-anthropic"),
        (
            "gemini",
            "generativelanguage.googleapis.com",
            "/v1beta/models/gemini-2.5-flash:generateContent",
            "x-goog-api-key",
            "fixture-gemini",
        ),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_official_transport(api, host, path, header, value, stream, wire):
    os.environ.update(AUTH)
    wire.api = api
    case = "text.sse" if stream else "text.json"
    assert cli("--send", "--case", case, "--max-tokens", "2048", api=api) == 0
    (call,) = wire.calls
    if api == "gemini" and stream:
        path = path.replace("generateContent", "streamGenerateContent?alt=sse")
    assert (call.method, call.host, call.path) == ("POST", host, path)
    assert call.headers[header] == value
    assert call.headers["accept"] == ("text/event-stream" if stream else "application/json")
    assert {k for k in call.headers if k in {"authorization", "x-api-key", "x-goog-api-key"}} == {header}
    assert call.headers["content-type"].startswith("application/json")
    if api == "gemini":
        assert call.body["generationConfig"]["maxOutputTokens"] == 2048
        assert "model" not in call.body and "stream" not in call.body
    else:
        assert call.body["model"] == MODELS[api] and call.body.get("stream", False) is stream
        limit = {
            "chat": "max_completion_tokens",
            "messages": "max_tokens",
            "responses": "max_output_tokens",
        }
        assert call.body[limit[api]] == 2048
    if api == "messages":
        assert call.headers["anthropic-version"] == "2023-06-01"


@pytest.mark.parametrize("status", [301, 302, 307, 308, 401, 429])
def test_no_redirect_or_retry(status, wire, tmp_path):
    os.environ.update(AUTH)
    wire.status = status
    report = tmp_path / "result.json"
    assert cli("--send", *COMPARE, *BOTH, "--max-calls", "4", "--json", "--out", str(report)) == 1
    assert [c.host for c in wire.calls] == ["api.openai.com", "gateway.example", "api.openai.com"]
    text = report.read_text(encoding="utf-8")
    sanitized(text)
    data = json.loads(text)
    assert data["calls"] == 3 and data["rows"][1]["http"] == [status]
    skipped = data["rows"][-1]
    assert (skipped["status"], skipped["reason"], skipped["calls"]) == ("SKIPPED", "target_stopped", 0)


def test_transport_exception_is_not_printed(wire):
    os.environ.update(AUTH)
    wire.error = True
    assert cli("--send", "--base-url", BASE) == 1
    assert len(wire.calls) == 1


@pytest.mark.parametrize("auth", ["native", "bearer"])
def test_gateway_auth_and_model(auth, wire):
    wire.api = "messages"
    os.environ["KYA_GATEWAY_KEY"] = AUTH["KYA_GATEWAY_KEY"]
    options = ["--gateway-auth", auth] if auth == "bearer" else []
    assert cli("--send", "--base-url", BASE, "--gateway-model", "alias", *options, api=wire.api) == 0
    (call,) = wire.calls
    assert (call.host, call.path, call.body["model"]) == ("gateway.example", "/v1/messages", "alias")
    if auth == "native":
        assert call.headers["x-api-key"] == "fixture-gateway" and "authorization" not in call.headers
    else:
        assert call.headers["authorization"] == "Bearer fixture-gateway" and "x-api-key" not in call.headers


def test_compare_uses_independent_keys_and_counts_both_cases(wire, tmp_path):
    os.environ.update(AUTH)
    report = tmp_path / "compare.json"
    limits = ("--max-calls", "4", "--max-tokens", "384")
    args = ("--send", *COMPARE, *BOTH, *limits, "--json", "--out", str(report))
    assert cli(*args) == 0
    assert [(c.host, c.headers["authorization"]) for c in wire.calls] == [
        ("api.openai.com", "Bearer fixture-openai"),
        ("gateway.example", "Bearer fixture-gateway"),
    ] * 2
    assert all(
        c.path == "/v1/chat/completions" and c.body["max_completion_tokens"] == 384 for c in wire.calls
    )
    text = report.read_text(encoding="utf-8")
    sanitized(text)
    suite = json.loads(text)
    assert suite["calls"] == 4
    assert [r["comparison"] for r in suite["rows"] if "comparison" in r] == ["PASS", "PASS"]
    assert cli(*args) == 2  # A conflicting output file must be detected before spending.
    assert len(wire.calls) == 4


def test_interactive_key_is_read_once_without_echo(wire, monkeypatch):
    prompts = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: prompts.append(prompt) or "fixture-openai")
    assert cli("--send") == 0
    assert len(prompts) == 1
    (call,) = wire.calls
    assert call.headers["authorization"] == "Bearer fixture-openai"


def test_interactive_input_aborts_before_echo_fallback(wire, monkeypatch):
    def fallback(prompt):
        warnings.warn("echo enabled", getpass.GetPassWarning)
        pytest.fail("continued with visible input")

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(getpass, "getpass", fallback)
    assert cli("--send") == 2
    assert not wire.calls


@pytest.mark.parametrize("compatible", [False, True])
def test_gateway_stream_profile_is_explicit_and_scoped(compatible, wire, capsys):
    wire.api, wire.suffix = "responses", True
    os.environ.update(AUTH)
    options = ["--stream-profile", "litellm"] if compatible else []
    args = ("--send", *COMPARE, "--case", "text.sse", "--max-calls", "2", "--json")
    code = cli(*args, *options, api=wire.api)
    assert code == (0 if compatible else 1)
    output = capsys.readouterr()
    sanitized("".join(output))
    control, candidate = json.loads(output.out)["rows"]
    assert control["status"] == "PASS" and "stream_profile" not in control
    assert candidate["status"] == ("PASS" if compatible else "FAIL")
    assert candidate["comparison"] == ("NOT_COMPARABLE" if compatible else "CANDIDATE_FAILED")
    assert len(wire.calls) == 2
    if compatible:
        assert "hint" not in candidate and "stream_profile_hint" not in candidate
    else:
        assert candidate["reason"] == "invalid_stream"
        assert candidate["stream_profile_hint"] == "litellm"
        assert "--stream-profile litellm" in candidate["hint"]
        assert "stream_adjustments" not in candidate


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize(
    "case,header,expected,actual",
    [
        (
            "text.sse",
            "Application/Vnd.Amazon.EventStream; private-body",
            "text/event-stream",
            "application/vnd.amazon.eventstream",
        ),
        ("text.json", "TEXT/HTML; charset=utf-8", "application/json", "text/html"),
        ("text.sse", "application/private-body", "text/event-stream", "other"),
        ("text.json", "", "application/json", "missing"),
    ],
)
def test_wrong_mime_is_safe_even_with_binary_body(
    case, header, expected, actual, as_json, monkeypatch, capsys
):
    os.environ.update(AUTH)
    monkeypatch.setattr(live, "_post", lambda *args: Reply(200, header, b"\xffprivate-body"))
    options = ["--json"] if as_json else []
    assert cli("--send", "--base-url", BASE, "--case", case, *options) == 1
    text = capsys.readouterr().out
    sanitized(text)
    assert "wrong_content_type" in text and "Content-Type" in text and expected in text
    assert "litellm" not in text
    if as_json:
        (row,) = json.loads(text)["rows"]
        assert row["content_type"] == {"turn": 1, "expected": expected, "actual": actual}
        assert row["status"] == "FAIL" and row["http"] == [200]
    else:
        assert "## Подсказки" in text
        assert {"other": "скрыт", "missing": "отсутствует"}.get(actual, actual) in text


def test_wrong_type_on_second_turn_and_valid_parameters(monkeypatch, capsys):
    os.environ.update(AUTH)

    def reply(req, *args):
        if req.turn == 2:
            return Reply(200, "application/json", b"private-body")
        return Reply(200, "Text/Event-Stream; charset=UTF-8", demo.transport(req).body)

    monkeypatch.setattr(live, "_post", reply)
    assert cli("--send", "--case", "tool.sse", "--max-calls", "2", "--json", api="messages") == 1
    text = capsys.readouterr().out
    sanitized(text)
    (row,) = json.loads(text)["rows"]
    assert row["content_type"]["turn"] == 2 and row["calls"] == 2 and "Ход 2" in row["hint"]


@pytest.mark.parametrize("gateway", [False, True])
def test_only_the_gateway_gets_profile_advice(gateway, monkeypatch, capsys):
    os.environ.update(AUTH)
    calls = []

    def reply(req, *args):
        calls.append(req.turn)
        raw = demo.transport(req)
        return Reply(200, raw.content_type, raw.body + "data: [DONE]\n\n")

    monkeypatch.setattr(live, "_post", reply)
    options = ["--base-url", BASE] if gateway else []
    assert cli("--send", "--case", "text.sse", *options, api="responses") == 1
    text = capsys.readouterr().out
    sanitized(text)
    assert calls == [1] and "invalid_stream" in text and "## Подсказки" in text
    assert ("--stream-profile litellm" in text) == gateway


@pytest.mark.parametrize("api", MODELS)
def test_broken_stream_gets_no_profile_advice(api, monkeypatch, capsys):
    os.environ.update(AUTH)
    monkeypatch.setattr(live, "_post", lambda *args: Reply(200, "text/event-stream", "data: [DONE]\n\n"))
    assert cli("--send", "--base-url", BASE, "--case", "text.sse", "--json", api=api) == 1
    (row,) = json.loads(capsys.readouterr().out)["rows"]
    assert row["reason"] == "invalid_stream" and "порядок событий" in row["hint"]
    assert "litellm" not in str(row)
