"""Observe one HTTP exchange. Keep only timings and provider-reported output counts."""

import re
from http.client import IncompleteRead
from time import perf_counter

from .common import parse_json
from .stream import _events

# SSE frames end with an empty line. CRLF is one line break, including across reads.
_END = re.compile(rb"(?:\r\n|\r(?!\n)|\n){2}")
_INVALID = (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError, OverflowError)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _function(item):
    return _text(item.get("name")) or _text(item.get("arguments"))


def _visible(api, frame):
    """Only public text or a function call counts. Skip thinking and empty metadata."""
    kind = frame.get("type")
    if api == "chat":
        for choice in frame.get("choices", []):
            part = choice.get("delta") or {}
            if _text(part.get("content")) or _function(part.get("function_call") or {}):
                return True
            if any(_function(call.get("function") or {}) for call in part.get("tool_calls") or []):
                return True
    elif api == "messages":
        if kind == "content_block_start":
            block = frame["content_block"]
            return (block["type"] == "text" and _text(block["text"])) or (
                block["type"] == "tool_use" and _text(block.get("name"))
            )
        if kind == "content_block_delta":
            delta = frame["delta"]
            return (delta["type"] == "text_delta" and _text(delta["text"])) or (
                delta["type"] == "input_json_delta" and _text(delta["partial_json"])
            )
    elif api == "gemini":
        return any(
            not part.get("thought")
            and (_text(part.get("text")) or _text((part.get("functionCall") or {}).get("name")))
            for candidate in frame.get("candidates", [])
            for part in candidate.get("content", {}).get("parts", [])
        )
    elif api == "responses":
        if kind in ("response.output_text.delta", "response.function_call_arguments.delta"):
            return _text(frame.get("delta"))
        if kind in ("response.content_part.added", "response.content_part.done"):
            return frame["part"]["type"] == "output_text" and _text(frame["part"].get("text"))
        if kind in ("response.output_text.done", "response.function_call_arguments.done"):
            return _text(frame.get("text")) or _text(frame.get("arguments"))
        if kind in ("response.output_item.added", "response.output_item.done", "response.completed"):
            items = frame["response"].get("output", []) if kind == "response.completed" else [frame["item"]]
            for item in items:
                if item["type"] == "function_call" and _function(item):
                    return True
                if item["type"] == "message" and any(
                    p["type"] == "output_text" and _text(p.get("text")) for p in item.get("content", [])
                ):
                    return True
    return False


def _count(api, obj):
    """Native output includes reasoning. Never estimate from bytes or event counts."""
    if api == "gemini":
        usage = obj["usageMetadata"]
        counts = (usage["candidatesTokenCount"], usage.get("thoughtsTokenCount", 0))
    else:
        counts = (obj["usage"]["completion_tokens" if api == "chat" else "output_tokens"],)
    if all(type(n) is int and n >= 0 for n in counts) and sum(counts) < 2**63:
        return sum(counts)
    return None


def _terminal(api, frame):
    if api == "responses":
        return frame.get("type") == "response.completed"
    if api == "messages":
        return frame.get("type") == "message_delta"
    if api == "gemini":
        return any(c.get("finishReason") for c in frame.get("candidates", []))
    return frame.get("choices") == [] or any(c.get("finish_reason") for c in frame.get("choices", []))


def _reasoning(api, event):
    if api == "chat":
        return any(
            (choice.get("delta") or {}).get(field)
            for choice in event.get("choices", [])
            for field in ("reasoning", "reasoning_content", "reasoning_details")
        )
    if api == "messages":
        return (
            event.get("content_block", {}).get("type") in ("thinking", "redacted_thinking")
            or event.get("delta", {}).get("type") == "thinking_delta"
        )
    if api == "responses":
        return (
            str(event.get("type", "")).startswith("response.reasoning")
            or event.get("item", {}).get("type") == "reasoning"
            or any(item.get("type") == "reasoning" for item in event.get("response", {}).get("output", []))
        )
    return False


def _visible_count(api, obj, tokens, reasoning):
    """Only for the longer plain-text speed probe. Ignore reported hidden reasoning."""
    if not tokens:
        return None
    if api == "gemini":
        return obj["usageMetadata"]["candidatesTokenCount"]
    details, field = {
        "chat": ("completion_tokens_details", "reasoning_tokens"),
        "responses": ("output_tokens_details", "reasoning_tokens"),
        "messages": ("output_tokens_details", "thinking_tokens"),
    }[api]
    hidden = (obj["usage"].get(details) or {}).get(field, None if reasoning else 0)
    if type(hidden) is int and 0 <= hidden <= tokens:
        return tokens - hidden
    return None


class Timing:
    """An optional per-call observer for live._post. No payloads survive the exchange."""

    def __init__(self, *, include_usage=True):
        self.include_usage = include_usage
        self.started = self.headers = self.first = self.ended = self.tokens = None
        self.sent = None
        self.chat_finished = False
        self.id_source = self.request_hash = None
        self.last_text = self.visible_tokens = None
        self.reasoning = False

    def stream_rate(self):
        # A buffered answer with one timestamp provides no decode-rate evidence.
        if (
            self.first is None
            or self.last_text is None
            or self.last_text <= self.first
            or not self.visible_tokens
            or self.visible_tokens < 32
        ):
            return None
        return round((self.visible_tokens - 1) / (self.last_text - self.first), 3)

    def start(self):
        self.started = perf_counter()

    def dispatched(self):
        self.sent = perf_counter()

    def phases(self):
        """Local send includes connection setup. Header wait includes network transit."""

        def duration(start, end):
            return round((end - start) * 1000, 3) if start is not None and end is not None else None

        return {
            "connect_and_send_ms": duration(self.started, self.sent),
            "wait_headers_ms": duration(self.sent, self.headers),
            "receive_ms": duration(self.headers, self.ended),
        }

    def finish(self):
        if self.ended is None:
            self.ended = perf_counter()

    def arm(self, sock, timeout):
        # Bound successive reads against the same deadline, even when pings keep arriving.
        remaining = timeout - (perf_counter() - self.started)
        if remaining <= 0:
            raise TimeoutError
        if sock is not None:
            sock.settimeout(remaining)

    def _frame(self, api, frame, arrived):
        try:
            for event in _events(frame.decode("utf-8")):
                if event is None:
                    continue
                if _visible(api, event):
                    if self.first is None:
                        self.first = arrived
                    # Responses 'done' and 'completed' repeat existing text.
                    if api != "responses" or event.get("type") == "response.output_text.delta":
                        self.last_text = arrived
                self.reasoning = self.reasoning or _reasoning(api, event)
                # Some Chat servers append usage in an empty choice after the finish chunk.
                placeholder = self.chat_finished and event.get("choices") == [{"index": 0, "delta": {}}]
                if _terminal(api, event) or placeholder:
                    self.chat_finished = api == "chat" and bool(event.get("choices"))
                    obj = event["response"] if api == "responses" else event
                    self.tokens = _count(api, obj)
                    self.visible_tokens = _visible_count(api, obj, self.tokens, self.reasoning)
        except _INVALID:
            # The normal protocol validator owns the verdict for malformed data.
            pass

    def read(self, response, sock, timeout, limit, req, content_type):
        self.headers = arrived = perf_counter()
        if self.headers - self.started > timeout:
            raise TimeoutError
        mime = content_type.partition(";")[0].strip().lower()
        stream = response.status == 200 and req.stream and mime == "text/event-stream"
        # HTTPResponse.read(n) may wait for n bytes, hiding the first token.
        read = getattr(response, "read1", None) or response.read
        declared = getattr(response, "length", None)
        if declared is not None and declared > limit:
            raise ValueError("response too large")
        body = bytearray()
        cursor = 0
        # The final read1 can close the socket for Connection: close. Do not rearm it.
        while declared is None or len(body) < declared:
            self.arm(sock, timeout)
            before = len(body)
            chunk = read(min(65536, limit + 1 - before))
            arrived = perf_counter()
            if arrived - self.started > timeout:
                raise TimeoutError
            if not chunk:
                # read1 returns an empty buffer even on a truncated Content-Length.
                if declared is not None:
                    raise IncompleteRead(b"", declared - len(body))
                break
            if before + len(chunk) > limit:
                raise ValueError("response too large")
            body.extend(chunk)
            if stream:
                # Only rescan up to three bytes at the boundary, even for long events.
                for end in _END.finditer(body, max(cursor, before - 3)):
                    self._frame(req.target.api, body[cursor : end.end()], arrived)
                    cursor = end.end()
        self.ended = arrived
        if response.status == 200 and not req.stream and mime == "application/json":
            try:
                self.tokens = _count(req.target.api, parse_json(body))
            except _INVALID:
                pass
        return bytes(body)

    def metrics(self):
        def ms(at):
            return (
                round((at - self.started) * 1000, 3)
                if at is not None and self.started is not None
                else None
            )

        # Effective throughput includes network and start-up time, not just decoding.
        elapsed = self.ended - self.started if self.ended is not None and self.started is not None else 0
        return {
            "headers_ms": ms(self.headers),
            "ttft_ms": ms(self.first),
            "total_ms": ms(self.ended),
            "output_tokens": self.tokens,
            "tps": round(self.tokens / elapsed, 3) if self.tokens is not None and elapsed > 0 else None,
        }
