"""Validate native Responses and Gemini SSE for tool calls or a text answer."""

from .stream import _events, _name, _object, _observe_reasoning, _require


def _outputs(output, parallel):
    """Map each non-reasoning output index to the exact string its deltas must reproduce."""
    _require(isinstance(output, list))
    values, ids, calls = {}, set(), set()
    for index, item in enumerate(output):
        if "id" in item:
            _require(_name(item["id"]) not in ids)
            ids.add(item["id"])
        if item["type"] == "reasoning":
            _require(item.get("status") in (None, "completed"))
            continue
        _require(item.get("status", "completed") == "completed")
        if item["type"] == "function_call":
            _require(not parallel or "id" in item)
            _require(_name(item["call_id"]) not in calls)
            calls.add(item["call_id"])
            _name(item["name"])
            _object(item["arguments"])
            values[index] = item["arguments"]
        else:
            _require(not parallel and item["type"] == "message" and item["role"] == "assistant")
            (part,) = item["content"]
            _require(part["type"] == "output_text")
            values[index] = _name(part["text"])
    _require(len(values) == (2 if parallel else 1))
    return values


def _summary_event(event, item, parts, pending):
    """Bind the public summary fragments to their own output item and part."""
    i = event["summary_index"]
    _require(event["item_id"] == _name(item["id"]))
    _require(type(i) is int and 0 <= i < len(item["summary"]))
    part = item["summary"][i]
    _require(part["type"] == "summary_text")
    key = event["output_index"], i
    kind = event["type"]
    if kind == "response.reasoning_summary_part.added":
        _require(key not in parts and event["part"]["type"] == "summary_text")
        _require(event["part"].get("text", "") in ("", part["text"]))
        pending.add(key)
    state, chunks = parts.setdefault(key, ("open", []))
    _require(state != "closed")
    if kind == "response.reasoning_summary_part.done":
        _require(key in pending and state == "done" and event["part"] == part)
        pending.remove(key)
        parts[key] = "closed", chunks
    elif kind == "response.reasoning_summary_text.done":
        _require(state == "open" and event["text"] == part["text"])
        parts[key] = "done", chunks
    elif kind == "response.reasoning_summary_text.delta":
        _require(state == "open")
        chunks.append(event["delta"])
    else:
        _require(kind == "response.reasoning_summary_part.added")


def _responses(events, parallel, *, report=None):
    # The terminal snapshot is the history the client must replay, including reasoning.
    frames = list(events)
    last = frames.pop()
    _require(last["type"] == "response.completed")
    reply = last["response"]
    _require(last.get("response_id", reply.get("id")) == reply.get("id"))
    _require(reply["status"] == "completed" and reply.get("error") is None)
    _require(reply.get("incomplete_details") is None)
    output = reply["output"]
    expected = _outputs(output, parallel)
    fragments = {index: [] for index in expected}
    summaries, pending = {}, set()
    added, closed, done = set(), set(), set()
    part_started = part_done = False
    for position, event in enumerate(frames):
        kind = event["type"]
        _require(event.get("response_id", reply.get("id")) == reply.get("id"))
        if kind in ("response.created", "response.in_progress"):
            _require(kind != "response.created" or position == 0)
            early = event["response"]
            _require(early.get("status") in ("queued", "in_progress") and early.get("error") is None)
            _require(early.get("id") == reply.get("id"))
            continue
        index = event["output_index"]
        _require(type(index) is int and 0 <= index < len(output) and index not in closed)
        item = output[index]
        for key, field in (("item_id", "id"), ("call_id", "call_id"), ("name", "name")):
            if key in event:
                _require(event[key] == item[field])
        if kind in ("response.output_item.added", "response.output_item.done"):
            snapshot = event["item"]
            if kind == "response.output_item.added":
                _require(index not in added and not fragments.get(index) and index not in done)
                _require(not any(k == index for k, _ in summaries))
                added.add(index)
                for key in ("type", "id", "call_id", "name", "role"):
                    _require(snapshot.get(key) == item.get(key))
                _require(snapshot.get("status") in (None, "in_progress", "completed"))
                if item["type"] == "message":
                    _require(snapshot.get("content", []) in ([], item["content"]))
                initial = snapshot.get("arguments", "")
                _require(initial in ("", item.get("arguments")))
                if initial:
                    fragments[index].append(initial)
                if item["type"] == "reasoning":
                    _require(snapshot.get("summary", []) in ([], item.get("summary")))
            else:
                if snapshot != item:
                    _require(
                        item["type"] == "reasoning"
                        and isinstance(snapshot, dict)
                        and {k: v for k, v in snapshot.items() if k != "encrypted_content"}
                        == {k: v for k, v in item.items() if k != "encrypted_content"}
                    )
                    if report is not None:
                        report["reasoning_encrypted_mismatch"] = True
                closed.add(index)
            continue
        if item["type"] == "reasoning":
            _summary_event(event, item, summaries, pending)
            continue
        _require(index in expected and event["item_id"] == _name(item["id"]))
        if item["type"] == "message":
            prefix, field = "response.output_text", "text"
            _require(not part_done and type(event["content_index"]) is int and event["content_index"] == 0)
            if kind == "response.content_part.added":
                _require(
                    not (part_started or fragments[index] or done)
                    and event["part"]["type"] == "output_text"
                )
                _require(event["part"].get("text", "") in ("", expected[index]))
                part_started = True
                continue
            if kind == "response.content_part.done":
                _require(event["part"] == item["content"][0])
                part_done = True
                done.add(index)
                continue
        else:
            prefix, field = "response.function_call_arguments", "arguments"
        _require(index not in done)
        if kind == prefix + ".delta":
            fragments[index].append(event["delta"])
        else:
            _require(kind == prefix + ".done" and event[field] == expected[index])
            done.add(index)
    _require(added <= closed and not pending and (not part_started or part_done))
    if parallel:
        # A terminal snapshot must not hide a missing call in the stream consumed by the client.
        _require(expected.keys() <= added and expected.keys() <= done)
        _require(all(fragments.values()))
    for (index, i), (_, pieces) in summaries.items():
        if pieces:
            _require("".join(pieces) == output[index]["summary"][i]["text"])
    for index, pieces in fragments.items():
        if pieces:
            _require("".join(pieces) == expected[index])
    return reply


def _gemini(events, parallel):
    parts = []
    response_id = role = None
    stopped = positive = False
    calls, ids = 0, set()
    for event in events:
        _require(not stopped and not event.get("promptFeedback", {}).get("blockReason"))
        positive = _observe_reasoning(
            positive, (event.get("usageMetadata") or {}).get("thoughtsTokenCount")
        )
        if "responseId" in event:
            response_id = response_id or _name(event["responseId"])
            _require(event["responseId"] == response_id)
        (candidate,) = event["candidates"]
        index = candidate.get("index", 0)
        _require(type(index) is int and index == 0)
        content = candidate.get("content", {})
        if "role" in content:
            _require(content["role"] == "model")
            role = "model"
        chunk = content.get("parts", [])
        _require(isinstance(chunk, list) and (chunk or "finishReason" in candidate))
        for part in chunk:
            if "thoughtSignature" in part:
                _name(part["thoughtSignature"])
            if "functionCall" in part:
                _require(part.keys() <= {"functionCall", "thoughtSignature"})
                calls += 1
                _require(calls <= (2 if parallel else 1))
                call = part["functionCall"]
                _require(call.keys() <= {"id", "name", "args"} and isinstance(call["args"], dict))
                _name(call["name"])
                if "id" in call:
                    _require(_name(call["id"]) not in ids)
                    ids.add(call["id"])
            else:
                _require(part.keys() <= {"text", "thought", "thoughtSignature"})
                _require(isinstance(part["text"], str) and isinstance(part.get("thought", False), bool))
                if part == {"text": ""}:
                    continue
            parts.append(part)
        if "finishReason" in candidate:
            _require(candidate["finishReason"] == "STOP")
            stopped = True
    _require(stopped and role and (calls or any(p["text"] for p in parts if not p.get("thought"))))
    _require(not parallel or calls == 2)
    reply = {"candidates": [{"content": {"role": role, "parts": parts}, "finishReason": "STOP"}]}
    # Earlier chunks may carry partial counts. Only use the terminal metadata.
    if "usageMetadata" in event:
        reply["usageMetadata"] = event["usageMetadata"]
    return reply


def assemble_native(
    api: str, content_type: str, body: str, *, parallel: bool = False, report: dict | None = None
) -> dict:
    """Assemble a complete captured SSE body without disclosing invalid payloads."""
    try:
        _require(api in ("responses", "gemini") and isinstance(body, str) and isinstance(content_type, str))
        _require(content_type.partition(";")[0].strip().lower() == "text/event-stream")
        if api == "responses":
            return _responses(_events(body), parallel, report=report)
        return _gemini(_events(body), parallel)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("Invalid or incomplete native stream") from None
