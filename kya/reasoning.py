"""Single-turn JSON and SSE probes for observable reasoning signals."""

from dataclasses import replace
from functools import partial

from . import contract as c
from . import usage
from .textstream import CHAT_REASONING_FIELDS

MODE_APIS = {
    "effort": ("chat", "responses"),
    "budget": ("messages", "gemini"),
    "adaptive": ("messages",),
    "level": ("gemini",),
    "level_high": ("gemini",),
}

_TASK = "Calculate (12 + 4) * 4. Reply with only the integer."
_ANSWER = "64"
_BUDGET = 1024


def _request(api, model, on, cap, mode=None):
    if mode is not None and api not in MODE_APIS[mode]:
        raise ValueError("unsupported reasoning mode for API")
    body = c.text_request(api, model, _TASK)
    config = body.setdefault("generationConfig", {}) if api == "gemini" else body
    config[usage.LIMIT_FIELDS[api]] = cap
    effort = "medium" if on else "none"
    if api == "messages":
        if not on:
            body["thinking"] = {"type": "disabled"}
        elif mode == "adaptive":
            body["thinking"] = {"type": "adaptive"}
        else:
            body["thinking"] = {"type": "enabled", "budget_tokens": _BUDGET}
    elif api == "chat":
        body["reasoning_effort"] = effort
    elif api == "responses":
        body["reasoning"] = {"effort": effort}
        if on:
            body["reasoning"]["summary"] = "auto"
    elif mode in ("level", "level_high"):
        level = "HIGH" if mode == "level_high" else "MEDIUM"
        config["thinkingConfig"] = {"thinkingLevel": level, "includeThoughts": True}
    else:
        config["thinkingConfig"] = {"thinkingBudget": _BUDGET if on else 0, "includeThoughts": on}
    return body


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _claude(reply):
    # A signed block can omit the displayed text. Never require its contents.
    found = False
    for block in reply["content"]:
        if block["type"] == "thinking":
            c.require(
                isinstance(block.get("thinking"), str) and _nonempty(block.get("signature")),
                "invalid_reasoning",
            )
            found = True
        elif block["type"] == "redacted_thinking":
            c.require(_nonempty(block.get("data")), "invalid_reasoning")
            found = True
    return found


def _summary(items):
    found = False
    for item in items:
        summary = item.get("summary", [])
        c.require(isinstance(summary, list), "invalid_reasoning")
        for part in summary:
            c.require(
                isinstance(part, dict)
                and part.get("type") == "summary_text"
                and _nonempty(part.get("text")),
                "invalid_reasoning",
            )
            found = True
    return found


def _counter(api, reply):
    block = reply.get("usageMetadata" if api == "gemini" else "usage")
    if block is None:
        return None
    c.require(isinstance(block, dict), "invalid_usage")
    if api == "gemini":
        return usage._count(block, "thoughtsTokenCount", optional=True)
    details = block.get("completion_tokens_details" if api == "chat" else "output_tokens_details")
    if details is None:
        return None
    c.require(isinstance(details, dict), "invalid_usage")
    key = "thinking_tokens" if api == "messages" else "reasoning_tokens"
    return usage._count(details, key, optional=True)


def _check_visible_usage(api, reply, cap):
    # A native marker can stand alone, but it cannot override contradictory totals.
    block = reply.get("usageMetadata" if api == "gemini" else "usage")
    if block is None:
        return
    c.require(isinstance(block, dict), "invalid_usage")
    key = {"gemini": "candidatesTokenCount", "chat": "completion_tokens"}.get(api, "output_tokens")
    output = usage._count(block, key, optional=True)
    if output is not None:
        c.require(output > 0, "empty_output_usage")
        c.require(output <= cap, "output_limit_exceeded")
    c.require(usage._check_usage(api, reply, cap) != 0, "empty_output_usage")


def _check(api, model, send, *, on, stream=False, mode=None):
    cap = 2048 if on else 128
    body = _request(api, model, on, cap, mode)
    if stream and api == "chat":
        body["stream_options"] = {"include_usage": True}
    raw = send(body)
    c.require(isinstance(raw, dict) and ("sse" in raw) == stream, "wrong_content_type")
    reply = c.decode(api, raw, tool=False)
    answer = c.final_text(api, reply).strip()
    marker = ambiguous = False
    if api == "messages":
        marker = _claude(reply)
    elif api == "responses":
        settings = reply.get("reasoning")
        if settings is not None:
            c.require(isinstance(settings, dict), "invalid_reasoning")
            effort = settings.get("effort")
            if effort is not None:
                c.require(_nonempty(effort), "invalid_reasoning")
                c.require(effort == body["reasoning"]["effort"], "conflicting_reasoning")
        items = [item for item in reply["output"] if item["type"] == "reasoning"]
        marker = _summary(items)
        ambiguous = bool(items) and not marker
    elif api == "gemini":
        for part in reply["candidates"][0]["content"]["parts"]:
            if part.get("thought"):
                c.require(_nonempty(part["text"]), "invalid_reasoning")
                marker = True
    else:
        # Nonstandard Chat fields cannot prove that the requested mode worked.
        message = reply["choices"][0]["message"]
        ambiguous = reply.get("_has_reasoning_fields") or any(message.get(k) for k in CHAT_REASONING_FIELDS)

    count = _counter(api, reply)
    c.require(not (marker and count == 0), "conflicting_reasoning")
    c.require(on or not (marker or count), "unexpected_reasoning")
    c.require(answer == _ANSWER, "incorrect_value")
    _check_visible_usage(api, reply, cap)
    if on:
        if not (marker or count):
            raise c.Inconclusive("missing_reasoning_evidence")
    elif (count is None and api != "messages") or ambiguous:
        raise c.Inconclusive("missing_reasoning_evidence")


def enabled(api, model, send):
    """Request reasoning and require a positive native signal."""
    _check(api, model, send, on=True)


def disabled(api, model, send):
    """Probe the explicit off setting on models that support it."""
    _check(api, model, send, on=False)


def enabled_stream(api, model, send):
    _check(api, model, send, on=True, stream=True)


def disabled_stream(api, model, send):
    _check(api, model, send, on=False, stream=True)


def for_mode(case, mode):
    """Bind the selected protocol controls to a copy of a built-in reasoning probe."""
    checks = {
        "reasoning.json": enabled,
        "reasoning.sse": enabled_stream,
        "reasoning_off.json": disabled,
        "reasoning_off.sse": disabled_stream,
    }
    if checks.get(case.name) is not case.check or case.stream != case.name.endswith(".sse"):
        raise ValueError("expected a built-in reasoning scenario")
    on = case.check in (enabled, enabled_stream)
    if not isinstance(mode, str) or mode not in MODE_APIS or (mode in ("level", "level_high") and not on):
        raise ValueError("unsupported reasoning mode")
    return replace(case, check=partial(_check, on=on, stream=case.stream, mode=mode))


def _demo_stream(api, reply):
    from .demo import _sse

    if api == "messages":
        frames = [{"type": "message_start", "message": {"role": "assistant", "content": []}}]
        for i, block in enumerate(reply["content"]):
            kind = block["type"]
            start = {"type": kind, kind: ""}
            field = "signature" if kind == "thinking" else "text"
            delta = {"type": field + "_delta", field: block[field]}
            frames.append({"type": "content_block_start", "index": i, "content_block": start})
            frames.append({"type": "content_block_delta", "index": i, "delta": delta})
            frames.append({"type": "content_block_stop", "index": i})
        frames.append({"type": "message_delta", "delta": {"stop_reason": "end_turn"}})
        frames.append({"type": "message_stop"})
    elif api == "chat":
        frames = [
            {"choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]}
            for part in reply["choices"][0]["message"]["content"]
        ]
        frames.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        frames.append({"choices": [], "usage": reply["usage"]})
    elif api == "responses":
        frames = []
        for i, item in enumerate(reply["output"]):
            event = {"item_id": item["id"], "output_index": i}
            if item["type"] == "reasoning":
                event.update(type="response.reasoning_summary_text.delta", summary_index=0)
                text = item["summary"][0]["text"]
            else:
                event.update(type="response.output_text.delta", content_index=0)
                text = item["content"][0]["text"]
            frames.extend([{**event, "delta": text[:1]}, {**event, "delta": text[1:]}])
        frames.append({"type": "response.completed", "response": reply})
    else:
        parts = reply["candidates"][0]["content"]["parts"]
        text = parts[-1]["text"]
        first = {"role": "model", "parts": [*parts[:-1], {"text": text[:1]}]}
        parts[:] = [{"text": text[1:]}]
        frames = [{"candidates": [{"content": first}]}, reply]
    return _sse(api, frames)


def demo_reply(request):
    """Offline peer with synthetic markers and internally consistent counters."""
    from .demo import _text

    api, body = request.target.api, request.body
    on = request.scenario in ("reasoning.json", "reasoning.sse")
    if api == "gemini":
        prompt = body["contents"][0]["parts"][0]["text"]
        config = body["generationConfig"]["thinkingConfig"]
        expected = {"thinkingBudget": 1024 if on else 0, "includeThoughts": on}
        level = {"thinkingLevel": "MEDIUM", "includeThoughts": True}
        c.require(
            config == expected or (on and config in (level, dict(level, thinkingLevel="HIGH"))),
            "wrong_probe",
        )
        c.require(config["includeThoughts"] is on, "wrong_probe")
    else:
        prompt = body["input" if api == "responses" else "messages"][0]["content"]
        c.require(body["model"] == request.target.model, "changed_model")
    c.require(prompt == _TASK, "wrong_probe")

    reply = _text(api, "64", False)
    tokens = 24 if on else 0
    if api == "messages":
        expected = {"type": "enabled", "budget_tokens": 1024} if on else {"type": "disabled"}
        thinking = body.get("thinking")
        c.require(thinking == expected or (on and thinking == {"type": "adaptive"}), "wrong_probe")
        if on:
            reply["content"].insert(0, {"type": "thinking", "thinking": "", "signature": "synthetic"})
    elif api == "gemini":
        reply["usageMetadata"] = {
            "promptTokenCount": 40,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": tokens,
            "totalTokenCount": 42 + tokens,
        }
        if on:
            reply["candidates"][0]["content"]["parts"].insert(0, {"thought": True, "text": "synthetic"})
    else:
        if api == "chat":
            c.require(body["reasoning_effort"] == ("medium" if on else "none"), "wrong_probe")
            if request.stream:
                c.require(body["stream_options"]["include_usage"] is True, "wrong_probe")
            inp, out = "prompt", "completion"
        else:
            expected = {"effort": "medium", "summary": "auto"} if on else {"effort": "none"}
            c.require(body["reasoning"] == expected and body["store"] is False, "wrong_probe")
            if on:
                summary = [{"type": "summary_text", "text": "synthetic"}]
                reply["output"].insert(0, {"type": "reasoning", "id": "r_1", "summary": summary})
            inp, out = "input", "output"
        reply["usage"] = {
            inp + "_tokens": 40,
            out + "_tokens": 2 + tokens,
            out + "_tokens_details": {"reasoning_tokens": tokens},
            "total_tokens": 42 + tokens,
        }
    return _demo_stream(api, reply) if request.stream else reply
