"""Use only in-memory HTTP doubles. No DNS, sockets, real environment or keys."""

import http.client
import json
import os
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kya import notify

ENV = "KYA_MONITOR_WEBHOOK"
EVENT = {"id": 41, "target": "sample-1", "at": 1700000000, "previous": "healthy", "state": "slow_ttft"}


@pytest.fixture(autouse=True)
def wire(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(os, "environ", {ENV: "https://hooks.example:8443/path?token=fixture"})
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    connection = Mock()
    connection.return_value.getresponse.return_value = SimpleNamespace(status=204)
    monkeypatch.setattr(http.client, "HTTPSConnection", connection)
    yield connection
    assert capsys.readouterr() == ("", "")


def test_only_public_fields_sent(wire):
    assert notify.deliver(dict(EVENT, body="private", url="https://elsewhere.example")) is True
    wire.assert_called_once_with("hooks.example", port=8443, timeout=5)
    conn = wire.return_value
    conn.set_debuglevel.assert_called_once_with(0)
    conn.request.assert_called_once()
    assert conn.request.call_args.args == ("POST", "/path?token=fixture")
    assert conn.request.call_args.kwargs["headers"] == {"Content-Type": "application/json"}
    assert json.loads(conn.request.call_args.kwargs["body"]) == EVENT
    conn.close.assert_called_once()


@pytest.mark.parametrize("status", [199, 200, 202, 299, 300, 307, 400, 429, 500])
def test_result_without_redirect_or_retry(wire, status):
    os.environ[ENV] = "https://hooks.example"
    conn = wire.return_value
    conn.getresponse.return_value.status = status
    assert notify.deliver(EVENT) is (200 <= status < 300)
    wire.assert_called_once()
    conn.request.assert_called_once()
    assert conn.request.call_args.args == ("POST", "/")
    conn.close.assert_called_once()


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "http://hooks.example/",
        "https://user:pass@hooks.example/",
        "https://localhost/",
        "https://sub.Localhost/",
        "https://test.local/",
        "https://a.internal/",
        "https://home.arpa/",
        "https://127.0.0.1/",
        "https://127.1/",
        "https://0x7f000001/",
        "https://[::1]/",
        "https://hooks.example:0/",
        "https://hooks.example:65536/",
        "https://hooks.example/path#fragment",
        "https://hooks.example\\@other.example/",
        "https://hooks.example/\r\nHello",
    ],
)
def test_missing_or_invalid_destination(wire, url):
    if url is None:
        del os.environ[ENV]
    else:
        os.environ[ENV] = url
    assert notify.deliver(EVENT) is False
    wire.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        dict(EVENT, id=True),
        dict(EVENT, at=-1),
        dict(EVENT, target="private.example"),
        dict(EVENT, target="bearer-example"),
        dict(EVENT, previous="bad string"),
        dict(EVENT, state="a" * 33),
        dict(EVENT, state=["text"]),
    ],
)
def test_invalid_event(wire, bad):
    assert notify.deliver(bad) is False
    wire.assert_not_called()


@pytest.mark.parametrize("method", ["request", "getresponse", "close"])
def test_failure_never_exposes_message(wire, method):
    conn = wire.return_value
    getattr(conn, method).side_effect = OSError("private body and address")
    assert notify.deliver(EVENT) is False
    wire.assert_called_once()
    conn.close.assert_called_once()
