"""Reassemble streamed tool calls from a captured SSE body."""

import io
import json

from .common import parse_json

CHAT_REASONING_FIELDS = ("reasoning", "reasoning_content", "reasoning_details")
_USAGE_BILLING_META_KEYS = ("cost", "cost_details")


def _same_final_usage(first, second):
    """Allow gateways to populate null/omitted billing metadata (like cost) in the final trailer."""
    if first == second:
        return True
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    if {k: v for k, v in first.items() if k not in _USAGE_BILLING_META_KEYS} != {
        k: v for k, v in second.items() if k not in _USAGE_BILLING_META_KEYS
    }:
        return False
    for key in _USAGE_BILLING_META_KEYS:
        if first.get(key) != second.get(key) and first.get(key) is not None:
            return False
    return True


def _require(ok):
    if not ok:
        raise ValueError("Invalid tool stream")


def _name(value):
    _require(isinstance(value, str) and value.strip())
    return value


def _observe_reasoning(positive, count):
    """Interim counters are not additive. A reported positive cannot turn into zero."""
    if count is None:
        return positive
    _require(type(count) is int and count >= 0 and not (positive and count == 0))
    return count > 0


def _object(raw):
    value = parse_json(raw)
    _require(isinstance(value, dict))
    return value


def _events(body, *, diagnostic=False):
    """Error frames are readable only during diagnosis of an already rejected stream."""
    data, event = [], ""
    for line in io.StringIO(body.removeprefix("\ufeff"), newline=None):
        line = line.removesuffix("\n")
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                if diagnostic:
                    _require(not event and value.strip())
                event = value.removeprefix(" ")
                _require(diagnostic or event != "error")
            elif field == "data":
                data.append(value.removeprefix(" "))
            elif diagnostic:
                _require(field in ("", "id", "retry"))
            continue
        if data:
            raw = "\n".join(data)
            if raw == "[DONE]":
                _require(event in ("", "message"))
                yield None
            else:
                obj = _object(raw)
                if diagnostic and event == "error":
                    _require(obj.get("type") == "error" or ("type" not in obj and "error" in obj))
                else:
                    _require(event in ("", "message", obj.get("type")))
                _require(diagnostic or (obj.get("error") is None and obj.get("type") != "error"))
                yield obj
        elif diagnostic:
            _require(not event)
        data, event = [], ""
    _require(not data and not event)


def _chat_trailer(frame):
    # A usage trailer cannot carry a second result or an error after the finish.
    return (
        frame["choices"] == []
        and isinstance(frame.get("usage"), dict)
        and frame.get("type") is None
        and not {
            "delta",
            "content",
            "message",
            "tool_calls",
            "finish_reason",
            "function_call",
            "refusal",
            "reasoning",
            "reasoning_content",
            "reasoning_details",
        }.intersection(frame)
    )


def _usage_placeholder(last, finish):
    _require(last.keys() <= {"id", "created", "model", "object", "choices", "usage"})
    _require(last.get("object", "chat.completion.chunk") == "chat.completion.chunk")
    _require(_name(last["id"]) == finish["id"] and finish.get("usage") is None)
    _require(finish["choices"][0]["finish_reason"] in ("stop", "tool_calls"))
    (choice,) = last["choices"]
    _require(type(choice["index"]) is int and choice == {"index": 0, "delta": {}})
    usage = last["usage"]
    counts = [usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")]
    _require(all(type(n) is int and n > 0 for n in counts))
    _require(counts[0] + counts[1] == counts[2])
    for field, key, bound in (
        ("prompt_tokens_details", "cached_tokens", counts[0]),
        ("completion_tokens_details", "reasoning_tokens", counts[1] - 1),
    ):
        details = usage.get(field)
        if details is not None:
            _require(isinstance(details, dict))
            count = details.get(key, 0)
            _require(type(count) is int and 0 <= count <= bound)


def _chat_prelude(first, chunk):
    # LiteLLM replaces Azure's prompt_filter_results with one empty metadata frame.
    _require(chunk["object"] == "chat.completion.chunk" and _name(chunk["id"]) and chunk["choices"])
    _require(type(chunk["created"]) is int and type(first["created"]) is int)
    _require(
        first
        == {
            "id": "",
            "object": chunk["object"],
            "model": _name(chunk["model"]),
            "created": chunk["created"],
            "choices": [],
        }
    )


def litellm_stream(api, body):
    """Unwrap only known LiteLLM frames. Keep the protocol validators authoritative."""
    frames = list(_events(body))
    notes = []
    if len(frames) < 2 or frames[-1] is not None:
        return body, notes
    if api == "chat" and frames[0] and frames[0].get("id") == "":
        _chat_prelude(frames[0], frames[1])
        frames.pop(0)
        notes.append("chat_empty_prelude")
    last = frames[-2]
    if api == "responses" and last and last.get("type") == "response.completed":
        _require(
            any(
                f
                and f.get("type")
                in ("response.output_text.delta", "response.function_call_arguments.delta")
                for f in frames
            )
        )
        frames.pop()
        notes.append("responses_done_suffix")
    elif (
        api == "chat"
        and last
        and isinstance(last.get("usage"), dict)
        and last.get("choices")
        and last["choices"][0].get("finish_reason") is None
    ):
        # A usage-only choice may follow the finish chunk. Never discard a late delta,
        # a second finish, a changed ID or additional choices.
        _require(len(frames) >= 3)
        _usage_placeholder(last, frames[-3])
        last["choices"] = []
        notes.append("chat_usage_placeholder")
    if not notes:
        return body, notes
    if api == "chat":
        # A transport may use a public alias. Check consistency on the wire.
        _require(len({_name(f["model"]) for f in frames if f and "model" in f}) <= 1)
    # _events already checked SSE labels, error frames and ambiguous JSON keys.
    return "".join("data: " + ("[DONE]" if f is None else json.dumps(f)) + "\n\n" for f in frames), notes


def _merge_message_usage(usage, update):
    _require(isinstance(update, dict))
    key = "output_tokens_details"
    details = update.get(key)
    if details is not None:
        _require(isinstance(details, dict))
        old = usage.get(key) or {}
        if "thinking_tokens" in details:
            count = details["thinking_tokens"]
            _require(count is not None)
            _observe_reasoning(bool(old.get("thinking_tokens")), count)
        usage[key] = {**old, **details}
    usage.update({k: v for k, v in update.items() if k != key})


def _messages(events, expected, *, input_report=None):
    stop_reason = "tool_use" if expected else "end_turn"
    state = "start"
    message, content = {}, []
    active, ids = {}, set()
    usage = {}
    for obj in events:
        kind = obj["type"]
        if kind == "ping" and state != "done":
            continue
        if "message_id" in obj and state != "start":
            _require(obj["message_id"] == message["id"])
        if kind == "message_start" and state == "start":
            message = obj["message"]
            _require(message["role"] == "assistant" and message.get("content", []) == [])
            _require(message.get("stop_reason") is None)
            if "usage" in message:
                _require(isinstance(message["usage"], dict))
                # The initial output count is provisional. The last delta reports the total.
                _merge_message_usage(
                    usage, {k: v for k, v in message["usage"].items() if k != "output_tokens"}
                )
            state = "ready"
        elif kind == "content_block_start" and state == "ready":
            index = obj["index"]
            _require(type(index) is int and index == len(content))
            block = obj["content_block"]
            # Only tool blocks may overlap. Replay in start order, even if they close in reverse.
            if active:
                _require(
                    block["type"] == "tool_use" and all(content[i]["type"] == "tool_use" for i in active)
                )
            if block["type"] == "tool_use":
                _require(len(ids) < expected)
                if input_report is not None:
                    if "input" not in block:
                        input_report["tool_input_format"] = "missing"
                    elif isinstance(block["input"], dict):
                        input_report.setdefault("tool_input_format", "object")
                    else:
                        input_report["tool_input_format"] = "invalid"
                if input_report is None or "input" in block:
                    _require(isinstance(block["input"], dict))
                _require(_name(block["id"]) not in ids)
                _name(block["name"])
                ids.add(block["id"])
            elif block["type"] == "redacted_thinking":
                _name(block["data"])
            else:
                _require(block["type"] in ("text", "thinking") and isinstance(block[block["type"]], str))
            content.append(block)
            active[index] = []
        elif kind in ("content_block_delta", "content_block_stop") and state == "ready":
            index = obj["index"]
            _require(type(index) is int and index in active)
            block = content[index]
            if kind == "content_block_stop":
                fragments = active.pop(index)
                if fragments:
                    block["input"] = _object("".join(fragments))
                if block["type"] == "tool_use":
                    # A missing initial input is recoverable only from this block's own deltas.
                    _require("input" in block)
                if block["type"] == "thinking":
                    _name(block["signature"])
                continue
            delta = obj["delta"]
            if block["type"] == "tool_use":
                _require(delta["type"] == "input_json_delta" and not block.get("input"))
                _require(delta.get("id", block["id"]) == block["id"])
                active[index].append(delta["partial_json"])
            else:
                allowed = {"text": ("text_delta",), "thinking": ("thinking_delta", "signature_delta")}
                _require(delta["type"] in allowed[block["type"]])
                key = delta["type"].removesuffix("_delta")
                _require(isinstance(delta[key], str) and (key != "thinking" or not block.get("signature")))
                block[key] = block.get(key, "") + delta[key]
        elif kind == "message_delta" and state == "ready":
            _require(not active and len(ids) == expected and obj["delta"]["stop_reason"] == stop_reason)
            if "usage" in obj:
                _merge_message_usage(usage, obj["usage"])
            state = "stop"
        elif kind == "message_stop" and state == "stop":
            state = "done"
        else:
            raise ValueError("Unexpected Messages event")
    _require(state == "done")
    if not expected:
        (text,) = [b["text"] for b in content if b["type"] == "text"]
        _name(text)
    reply = {"role": "assistant", "content": content, "stop_reason": stop_reason}
    if usage:
        reply["usage"] = usage
    return reply


def _chat(events, expected):
    response_id = None
    finished = done = usage = False
    tools, text = [None] * expected, []
    fragments = [[] for _ in tools]
    for obj in events:
        _require(not done)
        if obj is None:
            _require(finished)
            done = True
            continue
        if "id" in obj:
            response_id = response_id or _name(obj["id"])
            _require(response_id == obj["id"])
        if finished and not usage and _chat_trailer(obj):
            usage = True
            continue
        _require(not finished)
        (choice,) = obj["choices"]
        _require(type(choice["index"]) is int and choice["index"] == 0)
        delta = choice["delta"]
        _require(delta.get("role", "assistant") == "assistant")
        _require(
            all(
                k in ("role", "content", "tool_calls", *CHAT_REASONING_FIELDS) or v is None
                for k, v in delta.items()
            )
        )
        if delta.get("content") is not None:
            text.append(delta["content"])
        calls = delta.get("tool_calls")
        _require(calls is None or isinstance(calls, list))
        seen = set()
        for call in calls or ():
            index = call["index"]
            _require(type(index) is int and 0 <= index < expected and index not in seen)
            seen.add(index)
            function = call["function"]
            if tools[index] is None:
                _require(call["type"] == "function")
                tools[index] = {
                    "type": "function",
                    "id": _name(call["id"]),
                    "function": {"name": _name(function["name"])},
                }
            tool = tools[index]
            _require(
                call.get("id", tool["id"]) == tool["id"] and call.get("type", "function") == "function"
            )
            name = tool["function"]["name"]
            _require(function.get("name", name) == name)
            fragments[index].append(function.get("arguments", ""))
        if choice.get("finish_reason") is not None:
            _require(choice["finish_reason"] == "tool_calls" and all(tools))
            finished = True
    _require(done and len({tool["id"] for tool in tools}) == expected)
    for tool, pieces in zip(tools, fragments):
        arguments = "".join(pieces)
        _object(arguments)
        tool["function"]["arguments"] = arguments
    message = {"role": "assistant", "tool_calls": tools, "content": "".join(text) if text else None}
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


def assemble(api: str, content_type: str, body: str, *, parallel: bool = False, input_report=None) -> dict:
    """Validate SSE framing, order, identifiers and JSON without echoing payloads."""
    _require(api in ("messages", "chat") and isinstance(body, str) and isinstance(content_type, str))
    _require(content_type.partition(";")[0].strip().lower() == "text/event-stream")
    try:
        expected = 2 if parallel else 1
        if api == "messages":
            return _messages(_events(body), expected, input_report=input_report)
        return _chat(_events(body), expected)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("Invalid or incomplete tool stream") from None
