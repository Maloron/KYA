"""Weak hosting hints from response metadata. A gateway can copy or omit every signal."""

import re
from collections import Counter
from itertools import islice

from .common import parse_json
from .stream import _events

_MAX_BYTES = 1024 * 1024
_AZURE = {"azure.headers", "azure.filter"}
_BEDROCK = {"bedrock.headers", "bedrock.message_id", "bedrock.tool_id", "bedrock.eventstream"}
PLATFORMS = ("openai", "azure", "anthropic", "bedrock", "google", "vertex")
NATIVE = {"messages": "anthropic", "chat": "openai", "responses": "openai", "gemini": "google"}
LABELS = {
    "azure_possible": "есть признаки Azure OpenAI",
    "bedrock_possible": "есть признаки AWS Bedrock",
    "conflicting": "противоречивые признаки",
    "unknown": "недостаточно признаков",
}


def _objects(items):
    if isinstance(items, list):
        yield from (item for item in items if isinstance(item, dict))


def _check(obj):
    if (
        not isinstance(obj, dict)
        or obj.get("error") is not None
        or obj.get("type")
        in ("error", "response.error", "response.failed", "response.incomplete", "response.cancelled")
        or obj.get("status") in ("error", "failed", "incomplete", "cancelled")
        or obj.get("finish_reason") in ("error", "failed", "incomplete")
    ):
        raise ValueError


def _tools(items, signals, *, chat=False):
    kinds = ("function", "custom") if chat else ("tool_use", "server_tool_use")
    for tool in _objects(items):
        if tool.get("type") not in kinds:
            continue
        value = tool.get("id")
        if isinstance(value, str) and re.fullmatch(r"toolu_bdrk_[a-zA-Z0-9_-]+", value):
            signals.add("bedrock.tool_id")
            return


def _message_id(value, signals):
    if isinstance(value, str) and re.fullmatch(r"(?:chatcmpl-)?msg_bdrk_[a-zA-Z0-9_-]+", value):
        signals.add("bedrock.message_id")


def _message(obj, signals):
    _check(obj)
    if (
        obj.get("type") not in (None, "message")
        or obj.get("role") != "assistant"
        or not isinstance(obj.get("content"), list)
    ):
        raise ValueError
    _message_id(obj.get("id"), signals)
    _tools(obj.get("content"), signals)


def _filtered(source):
    results = source.get("content_filter_results") if isinstance(source, dict) else None
    return isinstance(results, dict) and any(isinstance(v, dict) and v for v in results.values())


def _prompt_filters(obj, signals):
    if any(_filtered(item) for item in _objects(obj.get("prompt_filter_results"))):
        signals.add("azure.filter")


def _chat(frame, signals, *, stream):
    shapes = (None, "", "chat.completion.chunk") if stream else (None, "chat.completion")
    choices = frame.get("choices")
    if frame.get("type") is not None or frame.get("object") not in shapes or not isinstance(choices, list):
        raise ValueError
    if not stream and not choices:
        raise ValueError
    _prompt_filters(frame, signals)
    for choice in choices:
        _check(choice)
        message = choice.get("delta" if stream else "message")
        _check(message)
        if message.get("role", "assistant" if stream else None) != "assistant":
            raise ValueError
        if _filtered(choice) or _filtered(choice.get("provider_specific_fields")):
            signals.add("azure.filter")
        _tools(message.get("tool_calls"), signals, chat=True)
    if choices:
        _message_id(frame.get("id"), signals)
    return bool(choices)


def _stream_hints(raw, signals):
    family = None
    finished = saw_choice = False
    for frame in _events(raw, diagnostic=True):
        if finished:
            raise ValueError
        if frame is None:
            if family != "chat" or not saw_choice:
                raise ValueError
            finished = True
            continue
        _check(frame)
        # The diagnostic parser also yields event:error envelopes with a null error field.
        if "error" in frame:
            raise ValueError
        kind = frame.get("type")
        if kind == "ping" and family in (None, "messages"):
            continue
        if kind == "message_start" and family is None:
            family = "messages"
            _message(frame.get("message"), signals)
        elif family == "messages":
            if kind == "content_block_start":
                _tools([frame.get("content_block")], signals)
            elif kind == "message_stop":
                finished = True
            elif kind == "message_delta":
                _check(frame.get("delta"))
            elif kind not in ("content_block_delta", "content_block_stop"):
                raise ValueError
        elif kind is None and family in (None, "chat"):
            family = "chat"
            saw_choice |= _chat(frame, signals, stream=True)
        elif isinstance(kind, str) and kind.startswith("response.") and family in (None, "responses"):
            family = "responses"
            response = frame.get("response")
            if "response" in frame or kind == "response.completed":
                _check(response)
            if kind == "response.completed":
                if response.get("status") != "completed":
                    raise ValueError
                _prompt_filters(response, signals)
                finished = True
        else:
            raise ValueError
    if not finished:
        raise ValueError


def _body_hints(body):
    signals = set()
    if isinstance(body, bytes) and 0 < len(body) <= _MAX_BYTES:
        raw = body.decode("utf-8-sig")
        if raw.lstrip().startswith("{"):
            obj = parse_json(raw)
            _check(obj)
            if obj.get("object") == "response" and obj.get("status") == "completed":
                _prompt_filters(obj, signals)
            elif "choices" in obj:
                _chat(obj, signals, stream=False)
            else:
                _message(obj, signals)
        else:
            _stream_hints(raw, signals)
    return signals


def _header_hints(headers):
    # HTTPMessage is not a Mapping. Read values only for relevant, explicitly named fields.
    get = getattr(headers, "get", None)
    azure = set()
    signals = set()
    for name in islice(headers if headers is not None else (), 256):
        if not isinstance(name, str) or len(name) > 128 or not name.isascii():
            continue
        key = name.lower()
        bedrock = re.fullmatch(r"x-amzn-bedrock-[a-z0-9][a-z0-9-]*", key)
        if not bedrock and key not in ("x-ms-region", "apim-request-id", "content-type"):
            continue
        if callable(get):
            value = get(name)
            if not isinstance(value, str) or not value.strip():
                continue
            if (
                key == "content-type"
                and value.partition(";")[0].strip().lower() == "application/vnd.amazon.eventstream"
            ):
                signals.add("bedrock.eventstream")
        if bedrock:
            signals.add("bedrock.headers")
        elif key != "content-type":
            azure.add(key)
    if len(azure) == 2:
        signals.add("azure.headers")
    return signals


def hints(headers, body: bytes) -> list[str]:
    """Inspect selected headers and a bounded response. Return only fixed, distinct labels."""
    signals = _header_hints(headers)
    try:
        signals.update(_body_hints(body))
    except (ValueError, RecursionError, OverflowError):
        # Malformed JSON or SSE cannot contribute body hints.
        pass
    return sorted(signals)


def summarize(signals) -> str:
    """Describe possible hosting only, without inferring model identity or a direct route."""
    seen = {signal for signal in signals if isinstance(signal, str)} - {"bedrock.eventstream"}
    if seen & _AZURE:
        return "conflicting" if seen & _BEDROCK else "azure_possible"
    return "bedrock_possible" if seen & _BEDROCK else "unknown"


class Observations:
    """Keep only closed-set counters, separately for each side of one live run."""

    def __init__(self):
        self.responses = 0
        self.signals = Counter()

    def observe(self, headers, body):
        self.responses += 1
        self.signals.update(hints(headers, body))

    def report(self):
        return {
            "http_200": self.responses,
            "signals": dict(sorted(self.signals.items())),
            "hint": summarize(self.signals),
        }


def checked_signals(info, successes):
    """Do not trust externally edited hints, labels or arbitrary metadata."""
    if not isinstance(info, dict) or set(info) != {"http_200", "signals", "hint"}:
        raise ValueError
    n = info["http_200"]
    counts = info["signals"]
    if type(n) is not int or n != successes or not isinstance(counts, dict):
        raise ValueError
    if not counts.keys() <= _AZURE | _BEDROCK or info["hint"] != summarize(counts):
        raise ValueError
    if any(type(c) is not int or not 1 <= c <= n for c in counts.values()):
        raise ValueError
    return set(counts)
