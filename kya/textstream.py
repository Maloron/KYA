"""Reassemble one text-only Chat or Messages answer from a complete SSE body."""

from .stream import (
    CHAT_REASONING_FIELDS,
    _chat_trailer,
    _events,
    _messages,
    _name,
    _observe_reasoning,
    _require,
    _same_final_usage,
)


def _chat(events):
    response_id = None
    fragments = []
    finished = trailer = done = False
    positive = reasoning_fields = False
    usage = None
    for obj in events:
        _require(not done)
        if obj is None:
            _require(finished)
            done = True
            continue
        if "id" in obj:
            response_id = response_id or _name(obj["id"])
            _require(obj["id"] == response_id)
        details = (obj.get("usage") or {}).get("completion_tokens_details") or {}
        positive = _observe_reasoning(positive, details.get("reasoning_tokens"))
        if finished:
            _require(not trailer and _chat_trailer(obj))
            _require(usage is None or _same_final_usage(usage, obj["usage"]))
            usage, trailer = obj["usage"], True
            continue
        (choice,) = obj["choices"]
        _require(type(choice["index"]) is int and choice["index"] == 0)
        delta = choice["delta"]
        _require(delta.get("role", "assistant") == "assistant")
        _require(
            all(k in ("role", "content", *CHAT_REASONING_FIELDS) or v is None for k, v in delta.items())
        )
        reasoning_fields |= any(delta.get(k) for k in CHAT_REASONING_FIELDS)
        if delta.get("content") is not None:
            fragments.append(delta["content"])
        if choice.get("finish_reason") is not None:
            _require(choice["finish_reason"] == "stop")
            finished = True
            usage = obj.get("usage")
    _require(done)
    message = {"role": "assistant", "content": _name("".join(fragments))}
    reply = {"choices": [{"message": message, "finish_reason": "stop"}]}
    if usage is not None:
        reply["usage"] = usage
    if reasoning_fields:
        # Retain presence alone. The visible text must never include reasoning.
        reply["_has_reasoning_fields"] = True
    return reply


def assemble_text(api: str, content_type: str, body: str) -> dict:
    """Return a normal reply for contract.finish without exposing invalid payloads."""
    try:
        _require(api in ("messages", "chat") and isinstance(body, str) and isinstance(content_type, str))
        _require(content_type.partition(";")[0].strip().lower() == "text/event-stream")
        events = _events(body)
        return _messages(events, 0) if api == "messages" else _chat(events)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("Invalid or incomplete text stream") from None
