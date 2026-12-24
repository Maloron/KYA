"""Extract billing evidence from an already validated, normalized text SSE body."""

from .meter import _MAX
from .stream import _events, _merge_message_usage, _require
from .usage import _count, _prompt_cache, _subset


def _snapshot(api, frame):
    """Return possible response IDs, a native usage block and whether it is final."""
    if api == "chat":
        choices = frame["choices"]
        final = not choices or choices[0].get("finish_reason") is not None
        return (frame.get("id"),), frame.get("usage"), final
    if api == "gemini":
        final = "finishReason" in frame["candidates"][0]
        return (frame.get("responseId"),), frame.get("usageMetadata"), final
    kind = frame["type"]
    if api == "responses":
        reply = (
            frame["response"]
            if kind in ("response.created", "response.in_progress", "response.completed")
            else {}
        )
        return (frame.get("response_id"), reply.get("id")), reply.get("usage"), kind == "response.completed"
    if api == "messages":
        if kind == "ping":
            return (), None, False
        message = frame["message"] if kind == "message_start" else {}
        delta = kind == "message_delta"
        block = frame.get("usage") if delta else message.get("usage")
        # A wrapper reference can contradict the native message ID, never supply it.
        reference = frame.get("message_id") if kind != "message_start" or message.get("id") else None
        return (
            (message.get("id"), reference),
            block,
            delta and bool(frame["delta"].get("stop_reason")),
        )
    raise ValueError("Unsupported API")


def _prompt(api, seen, final):
    """Return a lower bound and whether all fixed input components are known."""
    if api != "messages":
        cached = seen.get("read", 0) + seen.get("write", 0)
        _require(cached <= seen.get("input", _MAX))
        return seen.get("input", cached), "input" in seen
    split = seen.get("short", 0) + seen.get("long", 0)
    write = seen.get("write", split)
    # The other TTL may arrive in the delta. On the merged result meter._creation
    # also accepts a single TTL bucket as the whole write count.
    buckets = {"short", "long"}.intersection(seen)
    split_complete = len(buckets) == 2 or (final and bool(buckets))
    _require(split == write if split_complete else split <= write)
    known_write = "write" in seen or split_complete
    prompt = seen.get("input", 0) + seen.get("read", 0) + write
    return prompt, known_write and {"input", "read"} <= seen.keys()


def _check_totals(api, current, seen, final):
    """Check partial totals even if the input arrives later or the final total is omitted."""
    prompt, complete = _prompt(api, seen, final)
    if api == "gemini":
        parts = {"output", "thinking", "tool"}
        generated = sum(seen.get(k, 0) for k in parts)
    else:
        parts = {"output"}
        thinking = seen.get("thinking", 0)
        minimum = thinking + seen.get("visible", 0)
        if "output" in current:
            _require(current["output"] >= minimum and (not final or thinking < current["output"]))
        generated = max(seen.get("output", 0), minimum)

    if "total" in current:
        # Fixed input must fit beside everything already seen at this point.
        seen["input_cap"] = min(seen.get("input_cap", _MAX), current["total"] - generated)
        # Keep at most eight bounds, not a list of every frame. Any unreported
        # components must fit in later counts, which can only grow.
        missing = frozenset(parts - current.keys())
        remainder = current["total"] - sum(current.get(k, 0) for k in parts)
        bounds = seen.setdefault("bounds", {})
        # A later snapshot can expose only part of an earlier unreported subtotal.
        # Its total must still fit that subtotal plus the known other components.
        for subset, lower in bounds.items():
            _require(current["total"] >= lower + sum(seen.get(k, 0) for k in parts - subset))
        bounds[missing] = remainder
    _require(prompt <= seen.get("input_cap", _MAX) and prompt + generated <= _MAX)
    if complete:
        for missing, remainder in seen.get("bounds", {}).items():
            if missing <= current.keys():
                _require(remainder <= prompt + sum(current[k] for k in missing))


def _observe(api, block, seen, final):
    """Compare only overlapping counters. Output and total counts can grow."""
    _require(isinstance(block, dict))
    current = {}

    def record(name, value):
        if value is None:
            return
        _require(value <= _MAX and current.get(name, value) == value)
        previous = seen.get(name, value)
        _require(
            previous <= value if name in ("output", "total", "thinking", "tool") else previous == value
        )
        current[name] = value

    def count(name, key):
        record(name, _count(block, key, optional=True))

    def detail(name, key, field):
        record(name, _subset(block.get(key), field, _MAX))

    if api == "gemini":
        count("input", "promptTokenCount")
        count("read", "cachedContentTokenCount")
        count("output", "candidatesTokenCount")
        count("total", "totalTokenCount")
        for name, key in (("thinking", "thoughtsTokenCount"), ("tool", "toolUsePromptTokenCount")):
            # meter interprets omitted final thoughts and tool counts as zero.
            if final and key not in block:
                record(name, 0)
            else:
                count(name, key)
    elif api == "messages":
        count("input", "input_tokens")
        count("read", "cache_read_input_tokens")
        count("write", "cache_creation_input_tokens")
        count("output", "output_tokens")
        count("total", "total_tokens")
        detail("thinking", "output_tokens_details", "thinking_tokens")
        creation = block.get("cache_creation")
        if creation is not None:
            _require(
                isinstance(creation, dict)
                and creation.keys() <= {"ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"}
            )
        detail("short", "cache_creation", "ephemeral_5m_input_tokens")
        detail("long", "cache_creation", "ephemeral_1h_input_tokens")
    else:
        count("total", "total_tokens")
        for inp, out in (("prompt", "completion"), ("input", "output")):
            count("input", inp + "_tokens")
            count("output", out + "_tokens")
            read, write = _prompt_cache(block.get(inp + "_tokens_details"), _MAX)
            record("read", read)
            record("write", write)
            detail("thinking", out + "_tokens_details", "reasoning_tokens")
    if api != "gemini" and {"output", "thinking"} <= current.keys():
        visible = current["output"] - current["thinking"]
        _require(visible >= seen.get("visible", 0))
        seen["visible"] = visible
    seen.update(current)
    _check_totals(api, current, seen, final)


def _message_usage(start, delta):
    if "output_tokens" not in delta:
        return None
    # Only the input is fixed. An opening thinking count is not a final split.
    provisional = {"output_tokens", "output_tokens_details", "total_tokens"}
    block = {k: v for k, v in start.items() if k not in provisional}
    _merge_message_usage(block, delta)
    if start.get("cache_creation") is not None:
        block["cache_creation"] = {**start["cache_creation"], **(delta.get("cache_creation") or {})}
    return block


def extract(api: str, raw: str) -> dict:
    """Keep only the native ID and final usage for id_hash and meter.normalize."""
    ids, seen, start = set(), {}, {}
    terminal = None
    invalid = False
    for frame in _events(raw):
        if frame is None:
            continue
        candidates, block, final = _snapshot(api, frame)
        for value in candidates:
            if value is not None:
                ids.add(value if isinstance(value, str) and value.strip() else None)
        if block is None or invalid:
            continue
        try:
            _observe(api, block, seen, final)
            if final:
                _require(terminal is None or terminal == block)
                terminal = _message_usage(start, block) if api == "messages" else block
            elif api == "messages":
                start = block
        except ValueError:
            invalid = True
    result = {}
    if len(ids) == 1 and None not in ids:
        result["responseId" if api == "gemini" else "id"] = ids.pop()
    if invalid or terminal is not None:
        result["usageMetadata" if api == "gemini" else "usage"] = [] if invalid else terminal
    return result
