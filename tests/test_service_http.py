"""Exercise the WSGI boundary in memory, without a listener, worker or adapter."""

import json
from io import BytesIO
from unittest.mock import Mock, call
from wsgiref.util import setup_testing_defaults

import pytest

from kya.service_http import create_app
from kya.service_store import Conflict, NotFound


def _request(service, route, method="GET", data=b"", *, authorize=lambda env, scope: True, **extra):
    path, _, query = route.partition("?")
    raw = data if isinstance(data, bytes) else json.dumps(data).encode()
    env = {
        "REQUEST_METHOD": method,
        "SCRIPT_NAME": "",
        "PATH_INFO": "/v1/" + path,
        "QUERY_STRING": query,
        "CONTENT_TYPE": "application/json; charset=utf-8",
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": BytesIO(raw),
        "HTTP_ORIGIN": "https://example.invalid",
        **extra,
    }
    setup_testing_defaults(env)
    start = Mock()
    body = b"".join(create_app(service, authorize)(env, start))
    start.assert_called_once()
    status, pairs = start.call_args.args
    headers = dict(pairs)
    assert headers["Content-Type"].startswith("application/json")
    assert headers["Content-Length"] == str(len(body))
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert not any(key.lower().startswith("access-control-") for key in headers)
    if status.startswith("405"):
        assert headers["Allow"] in {"GET", "PUT", "GET, PUT", "POST"}
    return int(status[:3]), json.loads(body)


@pytest.mark.parametrize(
    "route,expected",
    [
        ("settings", call.settings()),
        ("overview", call.overview()),
        ("jobs", call.history()),
        ("jobs/23", call.detail(23)),
        (
            "jobs?limit=1&before=11&provider=one&target=vendor-a&kind=weekly&status=PASS&verdict=CONSISTENT",
            call.history(
                limit=1,
                before=11,
                provider="one",
                target="vendor-a",
                kind="weekly",
                status="PASS",
                verdict="CONSISTENT",
            ),
        ),
        (
            "jobs?limit=5&before=11&provider=one&target=vendor-a&kind=daily&status=PASS",
            call.history(
                limit=5, before=11, provider="one", target="vendor-a", kind="daily", status="PASS"
            ),
        ),
        ("forecast?month=2026-03", call.forecast("2026-03", include_onboarding=False, margin_pct=20)),
        (
            "forecast?month=2026-01&include_onboarding=true&margin_pct=0",
            call.forecast("2026-01", include_onboarding=True, margin_pct=0),
        ),
    ],
)
def test_read_routes(route, expected):
    service = Mock()
    result = {"message": "Данные проверки"}
    getattr(service, expected[0]).return_value = result
    policy = Mock(return_value=True)
    assert _request(service, route, authorize=policy) == (200, result)
    assert service.mock_calls == [expected]
    assert policy.call_args.args[1] == "read"


@pytest.mark.parametrize(
    "method,route,data,expected,status",
    [
        ("PUT", "settings", {"settings": {}, "revision": 0}, call.configure({}, expected_revision=0), 200),
        (
            "PUT",
            "schedule",
            {"enabled": False, "revision": 3},
            call.set_enabled(False, expected_revision=3),
            200,
        ),
        (
            "POST",
            "onboarding",
            {"target": "one", "revision": 4},
            call.onboard("one", expected_revision=4),
            202,
        ),
    ],
)
def test_writes_forward_revision_and_never_run_jobs(method, route, data, expected, status):
    service = Mock()
    getattr(service, expected[0]).return_value = {"id": 13}
    policy = Mock(return_value=True)
    assert _request(service, route, method, data, authorize=policy) == (status, {"id": 13})
    assert policy.call_args.args[1] == "write"
    assert service.mock_calls == [expected]


@pytest.mark.parametrize("decision", [None, False, "true", 1, RuntimeError("private")])
@pytest.mark.parametrize("method,route", [("GET", "settings"), ("PUT", "schedule"), ("POST", "onboarding")])
def test_only_explicit_permission_is_accepted_before_parsing(method, route, decision):
    service, stream = Mock(), Mock()
    policy = Mock(return_value=decision, side_effect=decision if isinstance(decision, Exception) else None)
    result = _request(service, route, method, b"private", authorize=policy, **{"wsgi.input": stream})
    assert result == (403, {"error": "forbidden"})
    assert policy.call_args.args[0]["REQUEST_METHOD"] == method
    assert not stream.mock_calls and not service.mock_calls


@pytest.mark.parametrize(
    "route",
    [
        "settings?path=private",
        "overview?now=1",
        "jobs/3?adapter=private",
        "jobs?before=0",
        "jobs?before=9223372036854775808",
        "jobs?limit=+1",
        "jobs?target=",
        "jobs?provider=x&%70rovider=y",
        "jobs?target=%ff",
        "jobs?status=%",
        "jobs?target=" + "a" * 2048,
        "forecast",
        "forecast?month=2026-13",
        "forecast?month=2026-01&month=2026-02",
        "forecast?month=2026-01&include_onboarding=1",
        "forecast?month=2026-01&margin_pct=-1",
    ],
)
def test_query_must_be_unambiguous_and_local_to_the_route(route):
    service = Mock()
    assert _request(service, route) == (400, {"error": "invalid_request"})
    assert not service.mock_calls


@pytest.mark.parametrize(
    "route,body",
    [
        ("settings", b'{"revision":1,"settings":{"x":1,"x":2}}'),
        ("settings", b'{"revision":1,"settings":{"price":1e999}}'),
        ("settings", b'{"revision":1,"settings":{"price":NaN}}'),
        ("settings", b"\xff"),
        ("settings", b"[" * 1500 + b"]" * 1500),
        ("settings", {"settings": [], "revision": 1}),
        ("settings", {"settings": {}, "revision": 1, "path": "private"}),
        ("schedule", b'{"revision":1,"enabled":false,"enabled":true}'),
        ("schedule", {"revision": True, "enabled": True}),
        ("schedule", {"revision": -1, "enabled": True}),
        ("schedule", {"revision": 1, "enabled": 1}),
        ("schedule", {"enabled": True}),
        ("schedule?revision=1", {"revision": 1, "enabled": True}),
        ("onboarding", {"revision": 1, "target": "one", "adapter": "private"}),
        ("onboarding", {"revision": 1, "target": "../private"}),
    ],
)
def test_strict_write_envelopes(route, body):
    service = Mock()
    method = "POST" if route == "onboarding" else "PUT"
    assert _request(service, route, method, body) == (400, {"error": "invalid_request"})
    assert not service.mock_calls


@pytest.mark.parametrize(
    "headers,status",
    [
        ({"CONTENT_TYPE": "text/plain"}, 415),
        ({"CONTENT_TYPE": "application/json; charset=utf-16"}, 415),
        ({"CONTENT_LENGTH": "1048577"}, 413),
        ({"CONTENT_LENGTH": ""}, 400),
        ({"CONTENT_LENGTH": "99"}, 400),
        ({"HTTP_TRANSFER_ENCODING": "chunked"}, 400),
        ({"HTTP_CONTENT_ENCODING": "gzip"}, 400),
    ],
)
def test_request_framing(headers, status):
    service = Mock()
    result = _request(service, "schedule", "PUT", {"enabled": True, "revision": 1}, **headers)
    assert result[0] == status
    assert not service.mock_calls


@pytest.mark.parametrize(
    "route,method,status",
    [("tick", "POST", 404), ("jobs/0", "GET", 404), ("schedule", "GET", 405), ("settings", "OPTIONS", 405)],
)
def test_no_worker_or_unlisted_method(route, method, status):
    service = Mock()
    assert _request(service, route, method)[0] == status
    assert not service.mock_calls


@pytest.mark.parametrize(
    "error,status,code",
    [
        (Conflict, 409, "conflict"),
        (NotFound, 404, "not_found"),
        (ValueError, 400, "invalid_request"),
        (RuntimeError, 500, "internal_error"),
    ],
)
def test_sanitized_errors(error, status, code):
    service = Mock()
    service.settings.side_effect = error("private")
    assert _request(service, "settings") == (status, {"error": code})


@pytest.mark.parametrize("response", ["private", {"private": float("nan")}])
def test_invalid_service_response_is_never_returned(response):
    service = Mock()
    service.overview.return_value = response
    assert _request(service, "overview") == (500, {"error": "internal_error"})
