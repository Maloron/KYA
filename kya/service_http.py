"""Embedded WSGI interface. The host owns authentication, CSRF checks and the worker."""

import json
import re
from http import HTTPStatus
from urllib.parse import parse_qsl

from .baseline import valid_tag
from .common import label, parse_json
from .service_store import Conflict, NotFound

_MAX_BODY = 1024 * 1024
_MAX_INT = 2**63 - 1
_METHODS = {
    "/v1/settings": "GET, PUT",
    "/v1/schedule": "PUT",
    "/v1/onboarding": "POST",
    "/v1/overview": "GET",
    "/v1/jobs": "GET",
    "/v1/forecast": "GET",
}
_ERRORS = {
    400: "invalid_request",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "body_too_large",
    415: "unsupported_media_type",
    500: "internal_error",
}


class _Reject(Exception):
    def __init__(self, status, allow=None):
        self.status = status
        self.allow = allow


def _integer(raw, minimum=0):
    if not re.fullmatch(r"0|[1-9][0-9]{0,18}", raw) or not minimum <= int(raw) <= _MAX_INT:
        raise ValueError
    return int(raw)


def _query(raw, allowed):
    if raw == "":
        return {}
    if len(raw) > 2048 or not raw.isascii() or re.search(r"%(?![0-9a-fA-F]{2})", raw):
        raise ValueError
    pairs = parse_qsl(
        raw, keep_blank_values=True, strict_parsing=True, errors="strict", max_num_fields=len(allowed)
    )
    params = dict(pairs)
    if len(params) != len(pairs) or not params.keys() <= allowed or "" in params.values():
        raise ValueError
    return params


def _body(environ, field):
    media = environ.get("CONTENT_TYPE", "").strip().lower()
    if not re.fullmatch(r'application/json(?:[ \t]*;[ \t]*charset[ \t]*=[ \t]*(?:utf-8|"utf-8"))?', media):
        raise _Reject(415)
    length = _integer(environ.get("CONTENT_LENGTH", ""), 1)
    if length > _MAX_BODY:
        raise _Reject(413)
    raw = environ["wsgi.input"].read(length)
    if len(raw) != length:
        raise ValueError
    try:
        body = parse_json(raw.decode("utf-8"))
    except RecursionError:
        raise ValueError from None
    if not isinstance(body, dict) or body.keys() != {"revision", field}:
        raise ValueError
    revision = body["revision"]
    if type(revision) is not int or not 0 <= revision <= _MAX_INT:
        raise ValueError
    return body[field], revision


def _dispatch(service, environ, method):
    path = environ.get("PATH_INFO", "")
    detail = re.fullmatch(r"/v1/jobs/([1-9][0-9]{0,18})", path)
    methods = "GET" if detail else _METHODS.get(path)
    if not methods:
        raise _Reject(404)
    if method not in methods.split(", "):
        raise _Reject(405, methods)
    query = environ.get("QUERY_STRING", "")
    if environ.get("HTTP_TRANSFER_ENCODING") or environ.get("HTTP_CONTENT_ENCODING"):
        raise ValueError
    if method == "GET" and environ.get("CONTENT_LENGTH", "") not in ("", "0"):
        raise ValueError
    if path == "/v1/jobs":
        params = _query(query, {"limit", "before", "provider", "target", "kind", "status", "verdict"})
        for key, value in params.items():
            params[key] = _integer(value, 1) if key in ("limit", "before") else label(value)
        return service.history(**params)
    if path == "/v1/forecast":
        params = _query(query, {"month", "include_onboarding", "margin_pct"})
        month = params.get("month", "")
        include = params.get("include_onboarding", "false")
        if not re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[0-2])", month) or include not in ("true", "false"):
            raise ValueError
        margin = _integer(params.get("margin_pct", "20"))
        return service.forecast(month, include_onboarding=include == "true", margin_pct=margin)
    if query:
        raise ValueError
    if detail:
        return service.detail(_integer(detail[1], 1))
    if path == "/v1/overview":
        return service.overview()
    if path == "/v1/settings":
        if method == "GET":
            return service.settings()
        settings, revision = _body(environ, "settings")
        if not isinstance(settings, dict):
            raise ValueError
        return service.configure(settings, expected_revision=revision)
    if path == "/v1/schedule":
        enabled, revision = _body(environ, "enabled")
        if type(enabled) is not bool:
            raise ValueError
        return service.set_enabled(enabled, expected_revision=revision)
    if path == "/v1/onboarding":
        target, revision = _body(environ, "target")
        if not valid_tag(target):
            raise ValueError
        return service.onboard(target, expected_revision=revision)
    raise _Reject(404)


def create_app(service, authorize):
    """Only an explicit True from authorize(environ, 'read' | 'write') grants access."""

    def app(environ, start_response):
        method = environ.get("REQUEST_METHOD", "")
        headers = [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
        ]
        try:
            allowed = authorize(environ, "read" if method == "GET" else "write") is True
        except Exception:  # noqa: BLE001 - a failing host policy must deny access
            allowed = False
        try:
            if not allowed:
                raise _Reject(403)
            result = _dispatch(service, environ, method)
            if not isinstance(result, dict):
                raise _Reject(500)
            status = 202 if method == "POST" else 200
        except _Reject as error:
            status = error.status
            if error.allow:
                headers.append(("Allow", error.allow))
        except Conflict:
            status = 409
        except NotFound:
            status = 404
        except ValueError:
            status = 400
        except Exception:  # noqa: BLE001 - host exceptions may contain credentials or local paths
            status = 500
        if status >= 400:
            result = {"error": _ERRORS[status]}
        try:
            body = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        except (ValueError, TypeError, RecursionError):
            status, body = 500, b'{"error":"internal_error"}'
        headers.append(("Content-Length", str(len(body))))
        start_response(f"{status} {HTTPStatus(status).phrase}", headers)
        return [b"" if method == "HEAD" else body]

    return app
