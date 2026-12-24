"""Diagnose already rejected SSE streams without changing the strict verdict."""

import json
import re

from .stream import _chat, _chat_prelude, _events, _messages, _name, _require
from .textstream import CHAT_REASONING_FIELDS

# Only structured codes are evidence. Text may mention an unrelated status or provider.
_CODES = {
    "upstream_access": {
        "401",
        "403",
        "407",
        "authentication_error",
        "permission_error",
        "invalid_api_key",
        "permission_denied",
        "unauthenticated",
    },
    "upstream_quota": {
        "402",
        "429",
        "rate_limit_error",
        "rate_limit_exceeded",
        "insufficient_quota",
        "resource_exhausted",
        "billing_error",
    },
    "upstream_request": {
        "400",
        "422",
        "invalid_argument",
        "invalid_request",
        "invalid_request_error",
        "invalid_prompt",
        "context_length_exceeded",
    },
    "upstream_error": {
        "server_error",
        "overloaded_error",
        "api_error",
        "internal",
        "internal_server_error",
        "unavailable",
    },
}


def _code(value):
    if type(value) is int:
        return 400 <= value <= 599
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9._-]*|[45][0-9]{2}", value):
        return False
    return value.lower() not in ("ok", "success", "completed", "none", "null")


def _reason(*values):
    codes = set()
    for value in values:
        if value is not None:
            _require(_code(value))
            codes.add(str(value).lower())
    _require(codes)
    reasons = {name for name, known in _CODES.items() if known & codes}
    if any(code.isdigit() and code.startswith("5") for code in codes):
        reasons.add("upstream_error")
    return reasons.pop() if len(reasons) == 1 else "upstream_unknown"


def _terminal(api, frame):
    """A message or event name alone is not enough. Never export provider strings."""
    kind = frame.get("type")
    _require(not frame.keys() & {"choices", "candidates", "delta", "content", "output", "usage"})
    _require(frame.get("status", "failed") == "failed")
    error = frame.get("error")
    if api == "responses" and kind == "response.failed":
        reply = frame["response"]
        _require(error is None and reply["status"] == "failed")
        _require(reply.get("incomplete_details") is None)
        error = reply["error"]
    else:
        _require(kind in (None, "error") and "response" not in frame)
        if api == "responses":
            _require(kind == "error" and "error" not in frame)
            error = frame
        elif api == "messages":
            _require(kind == "error")
    _require(isinstance(error, dict))
    _name(error["message"]).encode("utf-8")
    if api == "gemini":
        _require(type(error["code"]) is int)
        _require("status" not in error or isinstance(error["status"], str))
        return _reason(error["code"], error.get("status"))
    if api == "messages":
        _require(isinstance(error["type"], str) and error["type"].endswith("_error"))
    if api == "responses":
        return _reason(error["code"], error.get("type") if kind == "response.failed" else None)
    _require(error.get("type") is None or isinstance(error["type"], str))
    return _reason(error.get("code"), error.get("type"))


def json_failure_reason(api, body):
    """Keep ambiguous HTTP 200 error envelopes out of outage counts."""
    try:
        if api == "responses":
            # A non-streaming response can carry an error directly or in a failed snapshot.
            _require(body.get("status", "failed") == "failed" and not body.get("output"))
            error = body["error"]
            _name(error["message"]).encode("utf-8")
            return _reason(error.get("code"), error.get("type"))
        return _terminal(api, body)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        return "upstream_unknown"


class _Reported(Exception):
    """A native parser consumed the entire prefix and reached the verified failure."""


def _prefix(api, body):
    frames = _events(body, diagnostic=True)
    identities = set()
    key = {"chat": "id", "gemini": "responseId", "messages": "message_id", "responses": "response_id"}[api]
    for index, frame in enumerate(frames):
        _require(frame is not None)
        if api == "chat" and index == 0 and frame.get("id") == "":
            prelude, frame = frame, next(frames, None)
            _require(isinstance(frame, dict))
            _chat_prelude(prelude, frame)
        kind = frame.get("type")
        if key in frame:
            identities.add(_name(frame[key]))
        if api == "responses" and "response" in frame and "id" in frame["response"]:
            identities.add(_name(frame["response"]["id"]))
        if api == "messages" and kind == "message_start" and "id" in frame["message"]:
            identities.add(_name(frame["message"]["id"]))
        _require(len(identities) <= 1)
        if frame.get("error") is not None or kind in ("error", "response.failed"):
            reason = _terminal(api, frame)
            # Some gateways append exactly one transport marker, never another output.
            if api in ("chat", "responses"):
                _require(next(frames, None) is None)
            _require(next(frames, False) is False)
            raise _Reported(reason)
        if api == "messages":
            _require(kind not in ("message_delta", "message_stop"))
        if api == "gemini":
            _require("finishReason" not in frame["candidates"][0])
        yield frame


def _chat_prefix(events):
    # Reuse the normal call parser, but never accept an error after a finish.
    for frame in events:
        (choice,) = frame["choices"]
        _require(choice.get("finish_reason") is None)
        delta = choice["delta"]
        _require(delta.get("content") is None or isinstance(delta["content"], str))
        for field in CHAT_REASONING_FIELDS:
            delta.pop(field, None)
        for call in delta.get("tool_calls") or ():
            _require(isinstance(call["function"].get("arguments", ""), str))
        yield frame


_RESPONSE_FIELDS = {
    "response.output_text": ("message", "text"),
    "response.content_part": ("message", "part"),
    "response.function_call_arguments": ("function_call", "arguments"),
    "response.reasoning_summary_part": ("reasoning", "part"),
    "response.reasoning_summary_text": ("reasoning", "text"),
}


def _responses_prefix(events):
    # A failed response may have no output snapshot. Bind each observed slot in
    # both directions without requiring that pending items have finished.
    ids, owners, kinds, closed = {}, {}, {}, set()
    done_fields = set()
    for index, frame in enumerate(events):
        kind = frame["type"]
        if kind in ("response.created", "response.in_progress"):
            _require(kind != "response.created" or index == 0)
            response = frame["response"]
            _require(response["status"] in ("queued", "in_progress") and response.get("error") is None)
            continue
        slot = frame["output_index"]
        _require(type(slot) is int and slot >= 0 and slot not in closed)
        if kind in ("response.output_item.added", "response.output_item.done"):
            item = frame["item"]
            category = _name(item["type"])
            identity = _name(item["id"]) if "id" in item else None
            _require(frame.get("item_id", identity) == identity)
            if kind == "response.output_item.added":
                _require(slot not in kinds)
            else:
                closed.add(slot)
        else:
            identity = _name(frame["item_id"])
            family, _, action = kind.rpartition(".")
            category, field = _RESPONSE_FIELDS[family]
            if category == "reasoning":
                _require(type(frame["summary_index"]) is int and frame["summary_index"] >= 0)
            if category == "message":
                _require(type(frame["content_index"]) is int and frame["content_index"] == 0)
            key = (slot, family, frame["summary_index"] if category == "reasoning" else 0)
            _require(key not in done_fields)
            if action == "done":
                done_fields.add(key)
            if field == "part":
                _require(action in ("added", "done"))
                expected = "summary_text" if category == "reasoning" else "output_text"
                _require(frame["part"]["type"] == expected)
            else:
                _require(action in ("delta", "done"))
                _require(isinstance(frame["delta" if action == "delta" else field], str))
        _require(kinds.setdefault(slot, category) == category)
        if identity is not None:
            _require(ids.setdefault(slot, identity) == identity)
            _require(owners.setdefault(identity, slot) == slot)


def responses_encrypted_only(body, expected):
    """Recheck a private copy for text probes only. Never return it for replay."""
    from .native_stream import _responses

    try:
        frames = list(_events(body))
        output = frames[-1]["response"]["output"]
        changed = visible = False
        for event in frames:
            if event["type"] == "response.output_text.delta" and event.get("delta"):
                visible = True
            if event["type"] != "response.output_item.done":
                continue
            item = event["item"]
            final = output[event["output_index"]]
            snapshot = json.dumps(final, sort_keys=True)
            if json.dumps(item, sort_keys=True) == snapshot:
                continue
            _require(item["type"] == "reasoning" and _name(item["id"]) == final["id"])
            _require(_name(item["encrypted_content"]) != _name(final["encrypted_content"]))
            # The normal parser must still verify IDs, summaries, deltas and completion.
            item["encrypted_content"] = final["encrypted_content"]
            _require(json.dumps(item, sort_keys=True) == snapshot)
            changed = True
        _require(changed and visible)
        reply = _responses(frames, False)
        (message,) = [item for item in reply["output"] if item["type"] == "message"]
        return message["content"][0]["text"].strip() == expected
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        return False


def failure_reason(api, body, *, allow_missing_input=False):
    """Return a fixed diagnostic. A malformed prefix, suffix or error remains invalid."""
    try:
        events = _prefix(api, body)
        if api == "messages":
            # Permit partial text or up to two pending tool calls, but no successful end.
            _messages(events, 2, input_report={} if allow_missing_input else None)
        elif api == "gemini":
            from .native_stream import _gemini

            _gemini(events, True)
        elif api == "chat":
            _chat(_chat_prefix(events), 2)
        else:
            _responses_prefix(events)
    except _Reported as error:
        return error.args[0]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        pass
    return "invalid_stream"
