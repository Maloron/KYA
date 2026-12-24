"""Single-call JSON checks of reported usage and truncation. No token or cost estimates."""

from .contract import Inconclusive, finish, require, single, text_request

LIMIT = 16
USAGE_LIMIT = 128
LIMIT_FIELDS = {
    "chat": "max_completion_tokens",
    "responses": "max_output_tokens",
    "messages": "max_tokens",
    "gemini": "maxOutputTokens",
}
SHORT = "Reply with exactly KYA_OK."
LONG = "Write the numbers from one to one hundred in English, one per line."


def _request(api, model, task, cap):
    body = text_request(api, model, task)
    config = body.setdefault("generationConfig", {}) if api == "gemini" else body
    config[LIMIT_FIELDS[api]] = cap
    return body


def _count(block, key, *, optional=False):
    if key not in block:
        if optional:
            return None
        raise Inconclusive("missing_usage")
    value = block[key]
    require(type(value) is int and value >= 0, "invalid_token_count")
    return value


def _subset(block, key, total):
    if block is None:
        return None
    require(isinstance(block, dict), "invalid_usage")
    value = _count(block, key, optional=True)
    require(value is None or value <= total, "usage_subset")
    return value


def _prompt_cache(details, total):
    """Some compatible APIs report writes and repeat the same count under two keys."""

    def counter(*names):
        counts = {_subset(details, key, total) for key in names} - {None}
        require(len(counts) <= 1, "usage_subset")
        return next(iter(counts), None)

    read = counter("cached_tokens", "cached_read_tokens")
    write = counter("cache_write_tokens", "cached_write_tokens")
    require((read or 0) + (write or 0) <= total, "usage_subset")
    return read, write


def _check_mirrors(block, out):
    """Check contradictory spellings even if another native counter is missing."""

    def limit(*keys):
        values = {_count(block, key) for key in keys if key in block}
        require(len(values) <= 1, "usage_total")
        value = next(iter(values), 2**31 - 1)
        require(value < 2**31, "invalid_token_count")
        return value

    prompt = limit("input_tokens", "prompt_tokens")
    output = limit("output_tokens", "completion_tokens")
    splits = [
        _prompt_cache(block.get(key), prompt) for key in ("input_tokens_details", "prompt_tokens_details")
    ]
    cached = 0
    for counts in zip(*splits):
        values = set(counts) - {None}
        require(len(values) <= 1, "usage_subset")
        cached += sum(values)
    require(cached <= prompt, "usage_subset")
    other = "completion" if out == "output" else "output"
    native = _subset(block.get(out + "_tokens_details"), "reasoning_tokens", output)
    mirror = _subset(block.get(other + "_tokens_details"), "reasoning_tokens", output)
    require(native is None or mirror is None or native == mirror, "usage_subset")
    # Only a native count can explain a limit probe that spent its cap on reasoning.
    require(mirror != output or native == output, "empty_output_usage")
    return native


def _check_usage(api, reply, cap):
    """Validate all generated tokens, returning the non-reasoning count when known."""
    require(isinstance(reply, dict) and reply.get("error") is None, "upstream_error")
    block = reply.get("usageMetadata" if api == "gemini" else "usage")
    if block is None:
        raise Inconclusive("missing_usage")
    require(isinstance(block, dict), "invalid_usage")
    non_reasoning = None
    if api == "messages":
        # Both cache counters are separate from Claude's uncached input.
        inputs = (
            _count(block, "input_tokens"),
            _count(block, "cache_read_input_tokens", optional=True),
            _count(block, "cache_creation_input_tokens", optional=True),
        )
        if not any(inputs) and None in inputs:
            raise Inconclusive("missing_usage")
        require(any(inputs), "empty_input_usage")
        output = _count(block, "output_tokens")
        thinking = _subset(block.get("output_tokens_details"), "thinking_tokens", output)
        if thinking is not None:
            non_reasoning = output - thinking
    elif api == "gemini":
        prompt = _count(block, "promptTokenCount")
        non_reasoning = _count(block, "candidatesTokenCount")
        total = _count(block, "totalTokenCount")
        _subset(block, "cachedContentTokenCount", prompt)
        # Thoughts count towards generated tokens. Tool prompts belong to neither
        # candidates nor thoughts, and cached content is already in the prompt.
        thoughts = _count(block, "thoughtsTokenCount", optional=True)
        tool = _count(block, "toolUsePromptTokenCount", optional=True)
        output = non_reasoning + (thoughts or 0)
        require(prompt > 0, "empty_input_usage")
        require(total == prompt + output + (tool or 0), "usage_total")
    else:
        inp, out = ("prompt", "completion") if api == "chat" else ("input", "output")
        reasoning = _check_mirrors(block, out)
        prompt = _count(block, inp + "_tokens")
        output = _count(block, out + "_tokens")
        require(prompt > 0, "empty_input_usage")
        require(_count(block, "total_tokens") == prompt + output, "usage_total")
        if reasoning is not None:
            non_reasoning = output - reasoning
    require(output > 0, "empty_output_usage")
    require(output <= cap, "output_limit_exceeded")
    return non_reasoning


def usage(api, model, send):
    """Require a complete short text and internally consistent native counters."""
    reply = send(_request(api, model, SHORT, USAGE_LIMIT))
    require(_check_usage(api, reply, USAGE_LIMIT) != 0, "empty_output_usage")
    finish(api, reply, "KYA_OK")


def _items(value):
    require(isinstance(value, list) and all(isinstance(item, dict) for item in value), "unexpected_output")
    return value


def _partial_text(api, reply):
    """Read the native stop marker and any visible text without treating thoughts as text."""
    texts = []
    if api == "messages":
        hit = reply.get("stop_reason") == "max_tokens"
        require(reply.get("role") == "assistant", "bad_role")
        for part in _items(reply.get("content")):
            kind = part.get("type")
            if kind == "thinking":
                require(isinstance(part.get("thinking"), str), "unexpected_output")
            elif kind == "redacted_thinking":
                require(isinstance(part.get("data"), str), "unexpected_output")
            else:
                require(kind == "text", "unexpected_output")
                texts.append(part.get("text"))
    elif api == "chat":
        choice = single(_items(reply.get("choices")))
        hit = choice.get("finish_reason") == "length"
        message = choice.get("message")
        require(
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and message.get("refusal") in (None, "")
            and message.get("tool_calls") in (None, [])
            and message.get("function_call") is None,
            "unexpected_output",
        )
        if message.get("content") is not None:
            texts.append(message["content"])
    elif api == "gemini":
        require(not (reply.get("promptFeedback") or {}).get("blockReason"), "bad_finish")
        candidate = single(_items(reply.get("candidates")))
        hit = candidate.get("finishReason") == "MAX_TOKENS"
        content = candidate.get("content")
        if content is not None:
            require(isinstance(content, dict) and content.get("role") == "model", "bad_role")
            for part in _items(content.get("parts", [])):
                require(
                    part.keys() <= {"text", "thought", "thoughtSignature"}
                    and isinstance(part.get("text"), str)
                    and isinstance(part.get("thought", False), bool),
                    "unexpected_output",
                )
                if not part.get("thought"):
                    texts.append(part["text"])
    else:
        info = reply.get("incomplete_details")
        hit = (
            reply.get("status") == "incomplete"
            and isinstance(info, dict)
            and info.get("reason") == "max_output_tokens"
        )
        for item in _items(reply.get("output")):
            if item.get("type") == "reasoning":
                require(item.get("status") in (None, "completed", "incomplete"), "unexpected_output")
                continue
            require(item.get("status", "incomplete") in ("completed", "incomplete"), "unexpected_output")
            require(item.get("type") == "message" and item.get("role") == "assistant", "unexpected_output")
            for part in _items(item.get("content")):
                require(part.get("type") == "output_text", "unexpected_output")
                texts.append(part.get("text"))
    require(all(isinstance(text, str) for text in texts), "unexpected_output")
    return hit, any(text.strip() for text in texts)


def limit(api, model, send):
    """A short response alone cannot establish that the declared limit was applied."""
    reply = send(_request(api, model, LONG, LIMIT))
    non_reasoning = _check_usage(api, reply, LIMIT)
    hit, visible = _partial_text(api, reply)
    if visible:
        require(non_reasoning != 0, "empty_output_usage")
    if not hit or not visible:
        raise Inconclusive("limit_not_observed")


def demo_reply(request):
    """Emit the native counters and stop reason for a synthetic JSON exchange."""
    from .demo import _text

    api, body = request.target.api, request.body
    config = body["generationConfig"] if api == "gemini" else body
    cap = config[LIMIT_FIELDS[api]]
    if api == "gemini":
        task = body["contents"][0]["parts"][0]["text"]
    else:
        task = body["input" if api == "responses" else "messages"][0]["content"]
    cut = task == LONG
    require((cut and cap == 16) or (task == SHORT and cap == 128), "wrong_probe")
    reply = _text(api, "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight" if cut else "KYA_OK", False)
    output = 16 if cut else 3
    if api == "messages":
        reply["usage"] = {"input_tokens": 12, "output_tokens": output}
        if cut:
            reply["stop_reason"] = "max_tokens"
    elif api == "chat":
        reply["usage"] = {"prompt_tokens": 12, "completion_tokens": output, "total_tokens": 12 + output}
        if cut:
            reply["choices"][0]["finish_reason"] = "length"
    elif api == "responses":
        reply["usage"] = {"input_tokens": 12, "output_tokens": output, "total_tokens": 12 + output}
        if cut:
            reply["status"] = reply["output"][0]["status"] = "incomplete"
            reply["incomplete_details"] = {"reason": "max_output_tokens"}
    else:
        reply["usageMetadata"] = {
            "promptTokenCount": 12,
            "candidatesTokenCount": output,
            "totalTokenCount": 12 + output,
        }
        if cut:
            reply["candidates"][0]["finishReason"] = "MAX_TOKENS"
    return reply
