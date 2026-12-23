"""Normalize usage of successful synthetic exchanges, without retaining payloads."""

from . import usage
from .contract import APIS, Inconclusive, Violation, require

_MAX = 2**31 - 1
_EMPTY = dict.fromkeys(
    (
        "input_tokens",
        "output_tokens",
        "read_tokens",
        "write_tokens",
        "write_1h_tokens",
        "reasoning_tokens",
        "tool_tokens",
    )
)


def _creation(block):
    """The two Claude TTL buckets partition the reported write total."""
    write = usage._count(block, "cache_creation_input_tokens", optional=True)
    parts = block.get("cache_creation")
    if parts is None:
        return write, 0
    # A new TTL bucket requires a new tariff. Never silently price it as 5 minutes.
    require(
        isinstance(parts, dict)
        and parts.keys() <= {"ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"},
        "invalid_usage",
    )
    short = usage._count(parts, "ephemeral_5m_input_tokens", optional=True)
    long = usage._count(parts, "ephemeral_1h_input_tokens", optional=True)
    if short is None and long is None:
        return write, 0
    total = (short or 0) + (long or 0)
    require(write is None or write == total, "usage_total")
    return total, long or 0


def _check_mirrors(block):
    """A second OpenAI spelling can contradict but never replace a native field."""
    for chat, responses, detail in (
        ("prompt_tokens", "input_tokens", "cached_tokens"),
        ("completion_tokens", "output_tokens", "reasoning_tokens"),
    ):
        totals = {usage._count(block, key) for key in (chat, responses) if key in block}
        require(len(totals) <= 1, "usage_total")
        limit = next(iter(totals), _MAX)
        require(limit <= _MAX, "invalid_token_count")
        parts = {usage._subset(block.get(key + "_details"), detail, limit) for key in (chat, responses)}
        require(len(parts - {None}) <= 1, "usage_subset")
        if detail == "reasoning_tokens" and totals:
            require(limit not in parts, "empty_output_usage")


def _normalize(api, reply, cap):
    require(api in APIS and type(cap) is int and 0 < cap <= _MAX, "invalid_usage")
    require(isinstance(reply, dict) and reply.get("error") is None, "upstream_error")
    block = reply.get("usageMetadata" if api == "gemini" else "usage")
    if block is None:
        raise Inconclusive("missing_usage")
    require(isinstance(block, dict), "invalid_usage")
    write, long, tool = None, 0, 0
    if api == "messages":
        write, long = _creation(block)
        if write is not None and "cache_creation_input_tokens" not in block:
            # An all-cache input may be represented only by the two TTL buckets.
            reply = {"usage": dict(block, cache_creation_input_tokens=write)}
    elif api in ("chat", "responses"):
        _check_mirrors(block)
    # Share the same native type, subtotal, cap and visible-output checks as usage.json.
    visible = usage._check_usage(api, reply, cap)
    require(visible != 0, "empty_output_usage")
    if api == "messages":
        read = block.get("cache_read_input_tokens")
        prompt = block["input_tokens"] + (read or 0) + (write or 0)
        output = block["output_tokens"]
        total = usage._count(block, "total_tokens", optional=True)
        require(total is None or total == prompt + output, "usage_total")
    elif api == "gemini":
        prompt = block["promptTokenCount"]
        read = block.get("cachedContentTokenCount")
        tool = block.get("toolUsePromptTokenCount", 0)
        output = block["candidatesTokenCount"] + block.get("thoughtsTokenCount", 0)
    else:
        inp, out = ("prompt", "completion") if api == "chat" else ("input", "output")
        prompt = block[inp + "_tokens"]
        read = (block.get(inp + "_tokens_details") or {}).get("cached_tokens")
        output = block[out + "_tokens"]
    require(prompt + output + tool <= _MAX, "invalid_token_count")
    # Gemini validates total = prompt + candidates + thoughts + tools, so an
    # omitted thoughts counter on a consistent result establishes zero.
    reasoning = None if visible is None else output - visible
    return {
        "usage_status": "ok",
        "input_tokens": prompt,
        "output_tokens": output,
        "read_tokens": read,
        "write_tokens": write,
        "write_1h_tokens": long,
        "reasoning_tokens": reasoning,
        "tool_tokens": tool,
    }


def normalize(api, reply, cap, *, reasoning_seen=False):
    """A missing field stays unknown. Never reuse partial counts for invalid usage."""
    try:
        row = _normalize(api, reply, cap)
        if reasoning_seen and row["reasoning_tokens"] == 0:
            # Nonstandard Chat fields are ambiguous. Keep the known total, not a guessed split.
            require(api == "chat", "conflicting_reasoning")
            row["reasoning_tokens"] = None
        return row
    except Inconclusive:
        return dict(_EMPTY, usage_status="missing")
    except Violation:
        return dict(_EMPTY, usage_status="invalid")


def cache_summary(rows):
    """Summarize successful exchanges only. Percentages use all valid reported usage."""
    valid = missing = invalid = hits = read_known = write_known = 0
    tokens = reads = writes = 0
    for row in rows:
        if row["usage_status"] == "missing":
            missing += 1
            continue
        if row["usage_status"] != "ok":
            invalid += 1
            continue
        valid += 1
        tokens += row["input_tokens"]
        if row["read_tokens"] is not None:
            read_known += 1
            reads += row["read_tokens"]
            hits += row["read_tokens"] > 0
        if row["write_tokens"] is not None:
            write_known += 1
            writes += row["write_tokens"]
    return {
        "successful": valid + missing + invalid,
        "valid_usage": valid,
        "missing_usage": missing,
        "invalid_usage": invalid,
        "read_known": read_known,
        "read_unknown": valid - read_known,
        "hits": hits if read_known else None,
        "hit_rate_pct": 100 * hits / valid if read_known else None,
        "read_tokens": reads if read_known else None,
        "input_tokens": tokens,
        "read_share_pct": 100 * reads / tokens if read_known else None,
        "lower_bound": 0 < read_known < valid,
        "write_known": write_known,
        "write_unknown": valid - write_known,
        "write_tokens": writes if write_known else None,
    }
