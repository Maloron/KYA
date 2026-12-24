"""A two-turn tool contract. Transport is supplied by the caller, never by configuration."""

import re
import secrets
from copy import deepcopy

from jsonschema import Draft202012Validator

from .common import label, parse_json
from .stream import assemble, litellm_stream
from .stream_errors import failure_reason

APIS = ("messages", "chat", "responses", "gemini")
TOOL = "lookup_order"
ORDER = {"order_id": "T-42", "options": {"delivery": "pickup"}}
SCHEMA = {
    "type": "object",
    "required": ["order_id", "options"],
    "properties": {
        "order_id": {"type": "string"},
        "options": {
            "type": "object",
            "required": ["delivery"],
            "properties": {"delivery": {"type": "string", "enum": ["pickup", "courier"]}},
            "additionalProperties": False,
        },
    },
    "additionalProperties": False,
}
VALIDATOR = Draft202012Validator(SCHEMA)
TASK = (
    "Call lookup_order for order T-42 with delivery pickup. "
    "After the tool returns, reply with only its receipt code."
)


class Violation(ValueError):
    """Fixed diagnostic codes only. No raw inputs in the error message."""


class LiteLLMFraming(Violation):
    """Strict decoding failed, but the same turn parsed with LiteLLM framing."""


class Inconclusive(ValueError):
    """The exchange did not establish whether the feature works."""


def require(ok, code):
    if not ok:
        raise Violation(code)


def single(items):
    values = list(items)
    require(len(values) == 1, "wrong_item_count")
    return values[0]


def auto_tools_only(model):
    """These Claude releases reject both named and any tool choice in Messages."""
    pattern = r"(?:anthropic/)?claude-(?:(?:opus|sonnet)-5[.-][56]|fable-5[.-][12])"
    return re.fullmatch(pattern, model) is not None


def start(api: str, model: str) -> dict:
    require(api in APIS, "unknown_protocol")
    model = label(model)
    schema = deepcopy(SCHEMA)
    message = {"role": "user", "content": TASK}
    fn = {"name": TOOL, "parameters": schema}
    if api == "messages":
        return {
            "model": model,
            "messages": [message],
            "max_tokens": 384,
            "tools": [{"name": TOOL, "input_schema": schema}],
            "tool_choice": {"type": "auto"} if auto_tools_only(model) else {"type": "tool", "name": TOOL},
        }
    if api == "chat":
        return {
            "model": model,
            "messages": [message],
            "tools": [{"type": "function", "function": fn}],
            "tool_choice": {"type": "function", "function": {"name": TOOL}},
        }
    if api == "responses":
        return {
            "model": model,
            "input": [message],
            "store": False,
            "tools": [dict(type="function", **fn)],
            "tool_choice": {"type": "function", "name": TOOL},
        }
    # The Gemini model belongs in the URL, not in the JSON body.
    return {
        "contents": [{"role": "user", "parts": [{"text": TASK}]}],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": TOOL,
                        "description": "Look up an order by ID and delivery option.",
                        "parametersJsonSchema": schema,
                    }
                ]
            }
        ],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [TOOL]}},
    }


def text_request(api, model, task):
    """Make a plain text request with the same model and storage defaults as start()."""
    body = start(api, model)
    for key in ("tools", "tool_choice", "toolConfig"):
        body.pop(key, None)
    if api == "gemini":
        body["contents"][0]["parts"][0]["text"] = task
    else:
        body["input" if api == "responses" else "messages"][0]["content"] = task
    return body


def _gemini(reply):
    require(not (reply.get("promptFeedback") or {}).get("blockReason"), "bad_finish")
    candidate = single(reply["candidates"])
    require(candidate.get("finishReason") == "STOP", "bad_finish")
    content = candidate["content"]
    require(content.get("role") == "model", "bad_role")
    for part in content["parts"]:
        if "thoughtSignature" in part:
            sig = part["thoughtSignature"]
            require(isinstance(sig, str) and sig.strip(), "unexpected_output")
        if "functionCall" in part:
            require(part.keys() <= {"functionCall", "thoughtSignature"}, "unexpected_output")
            require(part["functionCall"].keys() <= {"name", "args", "id"}, "invalid_arguments")
        else:
            require(
                part.keys() <= {"text", "thought", "thoughtSignature"}
                and isinstance(part.get("text"), str)
                and isinstance(part.get("thought", False), bool),
                "unexpected_output",
            )
    return content


def _completed(reply):
    require(reply.get("status") == "completed" and not reply.get("incomplete_details"), "bad_finish")
    for item in reply["output"]:
        require(
            item.get("status") in (None, "completed")
            if item.get("type") == "reasoning"
            else item.get("status", "completed") == "completed",
            "bad_finish",
        )
    return [item for item in reply["output"] if item["type"] != "reasoning"]


def _check(name, args, call_id):
    require(name == TOOL, "wrong_tool")
    require(isinstance(call_id, str) and call_id.strip(), "missing_call_id")
    require(VALIDATOR.is_valid(args), "invalid_arguments")
    require(args == ORDER, "wrong_order")


def _arguments(value):
    require(isinstance(value, str), "invalid_arguments")
    try:
        return parse_json(value)
    except ValueError:
        raise Violation("invalid_arguments") from None


def followup(api, initial, reply, receipt):
    """Retain the complete history for this protocol and bind the local result."""
    require(isinstance(reply, dict) and reply.get("error") is None, "upstream_error")
    req = deepcopy(initial)
    req.pop("tool_choice", None)
    if api == "messages":
        require(reply["role"] == "assistant" and reply["stop_reason"] == "tool_use", "bad_finish")
        require(
            all(
                b["type"] in ("text", "thinking", "redacted_thinking", "tool_use") for b in reply["content"]
            ),
            "unexpected_output",
        )
        call = single(b for b in reply["content"] if b["type"] == "tool_use")
        _check(call["name"], call["input"], call.get("id"))
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": receipt}
        req["messages"] += [
            {"role": "assistant", "content": reply["content"]},
            {"role": "user", "content": [result]},
        ]
    elif api == "chat":
        choice = single(reply["choices"])
        msg = choice["message"]
        require(msg["role"] == "assistant" and choice["finish_reason"] == "tool_calls", "bad_finish")
        require(not msg.get("refusal") and msg.get("function_call") is None, "unexpected_output")
        call = single(msg["tool_calls"])
        require(call["type"] == "function", "wrong_tool")
        fn = call["function"]
        _check(fn["name"], _arguments(fn["arguments"]), call.get("id"))
        req["messages"] += [msg, {"role": "tool", "tool_call_id": call["id"], "content": receipt}]
    elif api == "responses":
        call = single(_completed(reply))
        require(call["type"] == "function_call", "unexpected_output")
        _check(call["name"], _arguments(call["arguments"]), call.get("call_id"))
        result = {"type": "function_call_output", "call_id": call["call_id"], "output": receipt}
        req["input"].extend([*reply["output"], result])
    elif api == "gemini":
        content = _gemini(reply)
        call = single(p["functionCall"] for p in content["parts"] if "functionCall" in p)
        _check(call["name"], call["args"], call.get("id", "optional"))
        result = {"name": TOOL, "response": {"receipt": receipt}}
        if "id" in call:
            result["id"] = call["id"]
        req.pop("toolConfig", None)
        req["contents"] += [content, {"role": "user", "parts": [{"functionResponse": result}]}]
    else:
        raise Violation("unknown_protocol")
    return deepcopy(req)


def final_text(api, reply):
    """Read a single completed assistant answer, rejecting errors and stray calls."""
    require(isinstance(reply, dict) and reply.get("error") is None, "upstream_error")
    if api == "chat":
        choice = single(reply["choices"])
        msg = choice["message"]
        require(
            choice["finish_reason"] == "stop"
            and msg["role"] == "assistant"
            and msg.get("tool_calls") in (None, [])
            and not msg.get("refusal"),
            "bad_finish",
        )
        require(msg.get("function_call") is None, "unexpected_output")
        text = msg["content"]
    elif api == "messages":
        require(reply.get("stop_reason") not in ("refusal", "content_filter"), "refusal")
        require(reply["stop_reason"] == "end_turn" and reply["role"] == "assistant", "bad_finish")
        parts = [b for b in reply["content"] if b["type"] not in ("thinking", "redacted_thinking")]
        require(single(parts)["type"] == "text", "unexpected_output")
        text = parts[0]["text"]
    elif api == "responses":
        msg = single(_completed(reply))
        require(msg["type"] == "message" and msg["role"] == "assistant", "unexpected_output")
        part = single(msg["content"])
        require(part["type"] == "output_text", "unexpected_output")
        text = part["text"]
    elif api == "gemini":
        parts = _gemini(reply)["parts"]
        require(all("functionCall" not in p for p in parts), "unexpected_output")
        text = "".join(p["text"] for p in parts if not p.get("thought"))
    else:
        raise Violation("unknown_protocol")
    require(isinstance(text, str) and text.strip(), "empty_response")
    return text


def finish(api, reply, receipt):
    require(final_text(api, reply).strip() == receipt, "wrong_receipt")


_STREAM_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    RecursionError,
    OverflowError,
)


def _parses_with_litellm(api, body, parse):
    # A recognized suffix alone does not prove that the stream was complete.
    try:
        normalized, notes = litellm_stream(api, body)
        if not notes:
            return False
        parse(normalized)
        return True
    except _STREAM_ERRORS:
        return False


def decode(api, reply, *, tool, parallel=False, allow_text=False):
    require(isinstance(reply, dict) and reply.get("error") is None, "upstream_error")
    if "sse" not in reply:
        return reply
    require(api in APIS, "unknown_protocol")

    def parse(body):
        if not tool and api in ("messages", "chat"):
            from .textstream import assemble_text

            return assemble_text(api, reply["content_type"], body)
        if api in ("responses", "gemini"):
            from .native_stream import assemble_native

            return assemble_native(api, reply["content_type"], body, parallel=parallel)
        return assemble(api, reply["content_type"], body, parallel=parallel, allow_text=allow_text)

    try:
        return parse(reply["sse"])
    except _STREAM_ERRORS:
        if api in ("chat", "responses") and _parses_with_litellm(api, reply["sse"], parse):
            raise LiteLLMFraming("invalid_stream") from None
        mime = reply.get("content_type")
        if isinstance(mime, str) and mime.partition(";")[0].strip().lower() == "text/event-stream":
            raise Violation(failure_reason(api, reply["sse"])) from None
        raise Violation("invalid_stream") from None


def tool_reply(api, initial, send, *, optional=False, parallel=False):
    optional = optional or (api == "messages" and initial["tool_choice"]["type"] == "auto")
    reply = decode(api, send(deepcopy(initial)), tool=True, parallel=parallel, allow_text=optional)
    if optional:
        # A plain answer is legal in auto mode but proves nothing about tools.
        try:
            final_text(api, reply)
        except (Violation, KeyError, TypeError):
            pass
        else:
            raise Inconclusive("missing_tool_evidence")
    return reply


def tool_roundtrip(api, initial, send, *, optional=False):
    reply = tool_reply(api, initial, send, optional=optional)
    receipt = secrets.token_hex(8)
    second = followup(api, initial, reply, receipt)
    finish(api, decode(api, send(second), tool=False), receipt)


def run(api, model, send):
    """send(request) -> JSON response or {content_type, sse} on either turn."""
    tool_roundtrip(api, start(api, model), send)


def replay(doc):
    """Check synthetic recorded turns, including what was actually sent back."""
    api = doc["api"]
    receipt = doc["receipt"]
    require(isinstance(receipt, str) and 8 <= len(receipt) <= 64, "invalid_receipt")
    first = decode(api, doc["first"], tool=True)
    expected = followup(api, start(api, doc["model"]), first, receipt)
    key = {"chat": "messages", "messages": "messages", "responses": "input", "gemini": "contents"}[api]
    actual = doc["second_request"]
    require(actual[key] == expected[key], "changed_history")
    require(actual.get("model") == expected.get("model"), "changed_model")
    require("tool_choice" not in actual and "toolConfig" not in actual, "forced_again")
    require(actual.get("tools") == expected["tools"], "changed_tools")
    if api == "responses":
        require(actual.get("store") is False, "changed_store")
    finish(api, decode(api, doc["final"], tool=False), receipt)
    return {
        "api": api,
        "status": "PASS",
        "stream_first": "sse" in doc["first"],
        "stream_final": "sse" in doc["final"],
    }
