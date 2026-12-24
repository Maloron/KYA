"""Two distinct tool calls in one turn, followed by one text answer in JSON or SSE."""

import json
import secrets
from copy import deepcopy
from typing import TYPE_CHECKING

from . import contract as c

if TYPE_CHECKING:
    from .core import Request


_ORDERS = {
    c.TOOL: c.ORDER,
    "quote_delivery": {"order_id": "T-81", "options": {"delivery": "courier"}},
}
_NO_ID = object()
_TASK = (
    "Call both tools once in parallel in the same turn. "
    f"Use lookup_order with {json.dumps(_ORDERS['lookup_order'])} "
    f"and quote_delivery with {json.dumps(_ORDERS['quote_delivery'])}. "
    "After both results, reply with only their receipt codes separated by one space, "
    "lookup_order first and quote_delivery second, regardless of call order."
)


def _start(api, model):
    req = c.start(api, model)
    if api == "gemini":
        req["contents"][0]["parts"][0]["text"] = _TASK
        req["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"] = list(_ORDERS)
        tools = req["tools"][0]["functionDeclarations"]
    else:
        req["input" if api == "responses" else "messages"][0]["content"] = _TASK
        tools = req["tools"]
        if api == "messages":
            choice = "auto" if c.auto_tools_only(model) else "any"
            req["tool_choice"] = {"type": choice, "disable_parallel_tool_use": False}
        else:
            req.update(tool_choice="required", parallel_tool_calls=True)
    other = deepcopy(tools[0])
    other.get("function", other)["name"] = "quote_delivery"
    if api == "gemini":
        other["description"] = "Get a delivery quote for an order."
    tools.append(other)
    return req


def _followup(api, req, reply, codes):
    c.require(isinstance(reply, dict) and reply.get("error") is None, "upstream_error")
    req.pop("tool_choice", None)
    req.pop("toolConfig", None)
    seen_ids, pending = set(), set(_ORDERS)

    def bind(name, args, call_id):
        c.require(name in pending, "wrong_tool")
        pending.remove(name)
        if call_id is not _NO_ID:
            c.require(isinstance(call_id, str) and call_id.strip(), "missing_call_id")
            c.require(call_id not in seen_ids, "duplicate_call_id")
            seen_ids.add(call_id)
        c.require(c.VALIDATOR.is_valid(args), "invalid_arguments")
        c.require(args == _ORDERS[name], "wrong_order")
        return codes[name]

    results = []
    if api == "messages":
        c.require(reply["role"] == "assistant" and reply["stop_reason"] == "tool_use", "bad_finish")
        for item in reply["content"]:
            if item["type"] in ("text", "thinking", "redacted_thinking"):
                continue
            c.require(item["type"] == "tool_use", "unexpected_output")
            code = bind(item["name"], item["input"], item.get("id"))
            results.append({"type": "tool_result", "tool_use_id": item["id"], "content": code})
        req["messages"] += [
            {"role": "assistant", "content": reply["content"]},
            {"role": "user", "content": results},
        ]
    elif api == "chat":
        choice = c.single(reply["choices"])
        msg = choice["message"]
        c.require(choice["finish_reason"] == "tool_calls" and msg["role"] == "assistant", "bad_finish")
        c.require(not msg.get("refusal") and msg.get("function_call") is None, "unexpected_output")
        for item in msg["tool_calls"]:
            c.require(item["type"] == "function", "wrong_tool")
            fn = item["function"]
            code = bind(fn["name"], c._arguments(fn["arguments"]), item.get("id"))
            results.append({"role": "tool", "tool_call_id": item["id"], "content": code})
        req["messages"] += [msg, *results]
    elif api == "responses":
        for item in c._completed(reply):
            c.require(item["type"] == "function_call", "unexpected_output")
            code = bind(item["name"], c._arguments(item["arguments"]), item.get("call_id"))
            results.append({"type": "function_call_output", "call_id": item["call_id"], "output": code})
        req["input"] += [*reply["output"], *results]
    else:
        content = c._gemini(reply)
        for part in content["parts"]:
            if "functionCall" not in part:
                continue
            call = part["functionCall"]
            code = bind(call["name"], call["args"], call.get("id", _NO_ID))
            result = {"name": call["name"], "response": {"receipt": code}}
            if "id" in call:
                result["id"] = call["id"]
            results.append({"functionResponse": result})
        req["contents"] += [content, {"role": "user", "parts": results}]
    c.require(not pending, "wrong_item_count")
    return deepcopy(req)


def check(api, model, send):
    """Require the final text in task order, independent of tool call order."""
    initial = _start(api, model)
    reply = c.tool_reply(api, initial, send, parallel=True)
    codes = {name: secrets.token_hex(8) for name in _ORDERS}
    if len(set(codes.values())) != len(codes):
        codes["quote_delivery"] += "0"
    second = _followup(api, initial, reply, codes)
    c.finish(api, c.decode(api, send(second), tool=False), " ".join(codes.values()))


# The peer calls quote_delivery first so echoing result positions cannot pass.
_DEMO_IDS = {"quote_delivery": "call_0", "lookup_order": "call_1"}


def _demo_first(api):
    calls = [
        {"name": name, "id": call_id, "args": deepcopy(_ORDERS[name])}
        for name, call_id in _DEMO_IDS.items()
    ]
    if api == "gemini":
        parts = [{"functionCall": item} for item in calls]
        parts[0]["thoughtSignature"] = "synthetic"
        message = {"role": "model", "parts": parts}
        return {"candidates": [{"content": message, "finishReason": "STOP"}]}
    if api == "messages":
        blocks = [{"type": "thinking", "thinking": "test", "signature": "synthetic"}]
        for item in calls:
            item["input"] = item.pop("args")
            blocks.append({"type": "tool_use", **item})
        return {"role": "assistant", "stop_reason": "tool_use", "content": blocks}
    items = []
    for i, item in enumerate(calls):
        fn = {"name": item["name"], "arguments": json.dumps(item["args"])}
        if api == "chat":
            items.append({"type": "function", "id": item["id"], "function": fn})
        else:
            items.append({"type": "function_call", "id": f"item_{i}", "call_id": item["id"], **fn})
    if api == "chat":
        message = {"role": "assistant", "content": None, "tool_calls": items}
        return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    reasoning = {"type": "reasoning", "id": "r_1", "summary": [], "encrypted_content": "synthetic"}
    return {"status": "completed", "output": [reasoning, *items]}


def _demo_frames(api, first):
    """Split both calls. Finish the second one first for the two indexed OpenAI protocols."""
    if api == "chat":
        head, tail = [], []
        for i, call in enumerate(first["choices"][0]["message"]["tool_calls"]):
            fn = call["function"]
            args = fn["arguments"]
            head.append({**call, "index": i, "function": {**fn, "arguments": args[:9]}})
            tail.append({"index": i, "function": {"arguments": args[9:]}})
        for delta in ({"role": "assistant", "tool_calls": head}, {"tool_calls": tail[::-1]}, {}):
            choice = {"index": 0, "delta": delta, "finish_reason": None if delta else "tool_calls"}
            yield {"id": "test", "choices": [choice]}
    elif api == "responses":
        prefix = "response.function_call_arguments."
        pending = []
        for i, item in enumerate(first["output"]):
            if item["type"] != "function_call":
                continue
            address = {"output_index": i, "item_id": item["id"]}
            yield {
                "type": "response.output_item.added",
                "output_index": i,
                "item": dict(item, arguments=""),
            }
            yield {"type": prefix + "delta", **address, "delta": item["arguments"][:9]}
            pending.append((address, item))
        for address, item in reversed(pending):
            yield {"type": prefix + "delta", **address, "delta": item["arguments"][9:]}
            yield {"type": prefix + "done", **address, "arguments": item["arguments"]}
            yield {
                "type": "response.output_item.done",
                "output_index": address["output_index"],
                "item": item,
            }
        yield {"type": "response.completed", "response": first}
    elif api == "messages":
        yield {"type": "message_start", "message": {"role": "assistant", "content": []}}
        for i, block in enumerate(first["content"]):
            if block["type"] == "thinking":
                start = {"type": "thinking", "thinking": ""}
                deltas = [{"type": key + "_delta", key: block[key]} for key in ("thinking", "signature")]
            else:
                start = {**block, "input": {}}
                args = json.dumps(block["input"])
                deltas = [{"type": "input_json_delta", "partial_json": s} for s in (args[:9], args[9:])]
            yield {"type": "content_block_start", "index": i, "content_block": start}
            for delta in deltas:
                yield {"type": "content_block_delta", "index": i, "delta": delta}
            yield {"type": "content_block_stop", "index": i}
        yield {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}
        yield {"type": "message_stop"}
    else:
        for part in first["candidates"][0]["content"]["parts"]:
            yield {"candidates": [{"content": {"role": "model", "parts": [part]}}]}
        yield {"candidates": [{"finishReason": "STOP"}]}


def demo_reply(request: "Request") -> dict:
    """Local peer. Recover each receipt by the ID issued on the first turn."""
    from .demo import _sse, _text

    api, req = request.target.api, request.body
    if request.turn == 1:
        first = _demo_first(api)
        return _sse(api, _demo_frames(api, first)) if request.stream else first
    if api == "messages":
        codes = {r["tool_use_id"]: r["content"] for r in req["messages"][-1]["content"]}
    elif api == "chat":
        codes = {r["tool_call_id"]: r["content"] for r in req["messages"][-2:]}
    elif api == "responses":
        codes = {r["call_id"]: r["output"] for r in req["input"][-2:]}
    else:
        results = [part["functionResponse"] for part in req["contents"][-1]["parts"]]
        codes = {r.get("id", _DEMO_IDS[r["name"]]): r["response"]["receipt"] for r in results}
    text = " ".join(codes[_DEMO_IDS[name]] for name in ("lookup_order", "quote_delivery"))
    return _text(api, text, request.stream)
