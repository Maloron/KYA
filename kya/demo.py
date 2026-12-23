"""Synthetic offline peers. No user data, network clients or credentials."""

import json
from copy import deepcopy

from . import contract as c
from .core import Reply


def first(api):
    args = {"order_id": "T-42", "options": {"delivery": "pickup"}}
    if api == "messages":
        tool = {"type": "tool_use", "id": "tool_7", "name": "lookup_order", "input": args}
        return {"role": "assistant", "content": [tool], "stop_reason": "tool_use"}
    if api == "chat":
        fn = {"name": "lookup_order", "arguments": json.dumps(args)}
        call = {"type": "function", "id": "call_7", "function": fn}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    if api == "responses":
        item = {
            "type": "function_call",
            "id": "item_9",
            "call_id": "call_7",
            "name": "lookup_order",
            "arguments": json.dumps(args),
        }
        return {"status": "completed", "output": [{"type": "reasoning", "id": "r_3", "summary": []}, item]}
    if api == "gemini":
        part = {
            "functionCall": {"name": "lookup_order", "args": args, "id": "f_3"},
            "thoughtSignature": "synthetic",
        }
        return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]}
    raise ValueError("unknown API")


def answer(api, req):
    if api == "messages":
        message, result = req["messages"][-2:]
        tool = result["content"][0]
        c.require(message["content"][0]["id"] == tool["tool_use_id"] == "tool_7", "bad_id")
        text = {"type": "text", "text": tool["content"]}
        return {"role": "assistant", "content": [text], "stop_reason": "end_turn"}
    if api == "chat":
        message, result = req["messages"][-2:]
        c.require(message["tool_calls"][0]["id"] == result["tool_call_id"] == "call_7", "bad_id")
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": result["content"]}}
            ]
        }
    if api == "responses":
        reasoning, call, result = req["input"][-3:]
        c.require(reasoning["id"] == "r_3" and call["call_id"] == result["call_id"] == "call_7", "bad_id")
        text = {"type": "output_text", "text": result["output"]}
        return {
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [text]}],
        }
    part = req["contents"][-2]["parts"][0]
    result = req["contents"][-1]["parts"][0]["functionResponse"]
    c.require(part.get("thoughtSignature") == "synthetic", "missing_signature")
    c.require(result["id"] == "f_3" and result["name"] == "lookup_order", "bad_id")
    model = {"role": "model", "parts": [{"text": result["response"]["receipt"]}]}
    return {"candidates": [{"finishReason": "STOP", "content": model}]}


def streamed(api):
    raw = first(api)
    if api == "chat":
        call = raw["choices"][0]["message"]["tool_calls"][0]
        args = call["function"]["arguments"]
        call["function"]["arguments"] = args[:11]
        next_call = {"index": 0, "function": {"arguments": args[11:]}}
        deltas = [
            {"role": "assistant", "tool_calls": [{"index": 0, **call}]},
            {"tool_calls": [next_call]},
            {},
        ]
        frames = [
            {
                "id": "test",
                "choices": [{"index": 0, "delta": d, "finish_reason": None if d else "tool_calls"}],
            }
            for d in deltas
        ]
    elif api == "messages":
        block = raw["content"][0]
        args = json.dumps(block["input"])
        frames = [
            {"type": "message_start", "message": {"role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {**block, "input": {}}},
            *[
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": p},
                }
                for p in (args[:11], args[11:])
            ],
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
    elif api == "responses":
        args = raw["output"][1]["arguments"]
        frames = [
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "item_id": "item_9",
                "delta": part,
            }
            for part in (args[:9], args[9:])
        ]
        frames.append({"type": "response.completed", "response": raw})
    elif api == "gemini":
        frames = [raw]
    else:
        raise ValueError("unsupported stream")
    return _sse(api, frames)


def _sse(api, frames):
    body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
    return {
        "content_type": "text/event-stream",
        "sse": body + ("data: [DONE]\n\n" if api == "chat" else ""),
    }


def _text(api, text, stream, *, usage=None, response_id=None):
    if api == "chat":
        if not stream:
            msg = {"role": "assistant", "content": text}
            return {"choices": [{"message": msg, "finish_reason": "stop"}]}
        frames = [
            {"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}
            for p in (text[:3], text[3:])
        ]
        frames.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        if response_id:
            frames[0]["id"] = response_id
        if usage:
            frames.append({"choices": [], "usage": usage})
    elif api == "messages":
        if not stream:
            return {
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
            }
        frames = [
            {"type": "message_start", "message": {"role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ]
        if usage:
            initial = {
                k: v for k, v in usage.items() if not k.startswith("output_tokens") and k != "total_tokens"
            }
            frames[0]["message"].update(id=response_id, usage=dict(initial, output_tokens=1))
            frames[-2]["usage"] = {k: v for k, v in usage.items() if k not in initial}
    elif api == "responses":
        msg = {
            "type": "message",
            "role": "assistant",
            "id": "msg_2",
            "content": [{"type": "output_text", "text": text}],
        }
        reply = {"status": "completed", "output": [msg]}
        if usage:
            reply.update(id=response_id, usage=usage)
        if not stream:
            return reply
        frames = [
            {
                "type": "response.output_text.delta",
                "item_id": "msg_2",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            },
            {"type": "response.completed", "response": reply},
        ]
    else:
        model = {"role": "model", "parts": [{"text": text}]}
        reply = {"candidates": [{"content": model, "finishReason": "STOP"}]}
        if usage:
            reply.update(responseId=response_id, usageMetadata=usage)
        if not stream:
            return reply
        frames = [reply]
    return _sse(api, frames)


def _check_input(request, mode):
    """Do not supply canned success if the scenario forgot its defining option."""
    api, body = request.target.api, request.body
    name = request.scenario.split(".")[0]
    if name not in ("structured", "task", "required", "auto", "refs", "no_tool"):
        return
    if request.turn == 2:
        c.require(mode is None, "forced_again")
        return
    if api == "gemini":
        prompt = body["contents"][0]["parts"][0]["text"]
    else:
        prompt = body["input" if api == "responses" else "messages"][0]["content"]
        c.require(body.get("model") == request.target.model, "changed_model")
    c.require(isinstance(prompt, str) and prompt.strip(), "missing_prompt")
    if api == "responses":
        c.require(body.get("store") is False, "changed_store")
    if name == "no_tool":
        expected = {"type": "none"} if api == "messages" else "none"
        valid = mode == "NONE" if api == "gemini" else body.get("tool_choice") == expected
        c.require(
            valid and body.get("tools") == c.start(api, request.target.model)["tools"],
            "missing_tool_choice",
        )
        c.require(prompt == "Reply with exactly KYA_OK.", "wrong_probe")
    if name == "structured":
        if api == "gemini":
            config = body["generationConfig"]
            c.require(config["responseMimeType"] == "application/json", "missing_json_mode")
            schema = config["responseJsonSchema"]
        else:
            fmt = (
                body["response_format"]
                if api == "chat"
                else body["output_config" if api == "messages" else "text"]["format"]
            )
            c.require(fmt["type"] == "json_schema", "missing_json_mode")
            if api == "chat":
                fmt = fmt["json_schema"]
            c.require(api == "messages" or fmt.get("strict") is True, "missing_strict")
            schema = fmt["schema"]
        c.require(schema == c.SCHEMA, "schema_mismatch")
    if name in ("required", "auto"):
        required = {"messages": "any", "gemini": "ANY"}.get(api, "required")
        expected = required if name == "required" else ("AUTO" if api == "gemini" else "auto")
        c.require(mode == expected and body.get("tools"), "missing_tool_choice")
    if name == "refs":
        from .extended import _tool_schema

        schema = _tool_schema(api, body)
        c.require(
            schema["properties"]["options"] == {"$ref": "#/$defs/options"}
            and schema["$defs"]["options"] == c.SCHEMA["properties"]["options"],
            "missing_ref",
        )


def transport(request):
    """Local reference peer. Select behavior from actual request fields."""
    api, body = request.target.api, request.body
    mode = body.get("tool_choice")
    if isinstance(mode, dict):
        mode = mode["type"]
    if api == "gemini":
        mode = body.get("toolConfig", {}).get("functionCallingConfig", {}).get("mode")
    _check_input(request, mode)
    if request.scenario.startswith("parallel."):
        from . import parallel

        reply = parallel.demo_reply(request)
    elif request.scenario.startswith(("image.", "pdf.")):
        from . import media

        reply = media.demo_reply(request)
    elif request.scenario.startswith("dialogue."):
        from . import dialogue

        reply = dialogue.demo_reply(request)
    elif request.scenario.startswith(("reasoning.", "reasoning_off.")):
        from . import reasoning

        reply = reasoning.demo_reply(request)
    elif request.scenario in ("usage.json", "limit.json"):
        from . import usage

        reply = usage.demo_reply(request)
    elif request.scenario == "reject_limit.json":
        from .usage import LIMIT_FIELDS

        field = LIMIT_FIELDS[api]
        if body.get("generationConfig", body).get(field) != -1:
            return Reply(200, "application/json", "{}")
        kind = {"status": "INVALID_ARGUMENT"} if api == "gemini" else {"type": "invalid_request_error"}
        return Reply(
            400, "application/json", json.dumps({"error": {**kind, "message": f"{field} must be positive"}})
        )
    elif request.scenario.startswith("structured."):
        reply = _text(api, '{"options":{"delivery":"pickup"},"order_id":"T-42"}', request.stream)
    elif request.turn == 2:
        reply = answer(api, body)
        if request.stream:
            reply = _text(api, _receipt(api, reply), True)
    elif "tools" in body and mode not in ("none", "NONE"):
        reply = streamed(api) if request.stream else first(api)
    else:
        reply = _text(api, "KYA_OK", request.stream)
    if request.stream:
        return Reply(200, reply["content_type"], reply["sse"])
    return Reply(200, "application/json", json.dumps(reply))


def _receipt(api, reply):
    return {
        "messages": lambda: reply["content"][0]["text"],
        "chat": lambda: reply["choices"][0]["message"]["content"],
        "responses": lambda: reply["output"][0]["content"][0]["text"],
        "gemini": lambda: reply["candidates"][0]["content"]["parts"][0]["text"],
    }[api]()


def simulate(api, stream=False):
    """Run both turns and return a synthetic replay for diagnostics."""
    doc = {"api": api, "model": "offline-example"}

    def send(request):
        if "first" not in doc:
            doc["first"] = streamed(api) if stream else first(api)
            return deepcopy(doc["first"])
        doc["second_request"] = request
        doc["final"] = answer(api, request)
        return doc["final"]

    c.run(api, doc["model"], send)
    doc["receipt"] = _receipt(api, doc["final"])
    return doc
