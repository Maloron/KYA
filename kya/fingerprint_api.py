"""Send one detector prompt. Keep the unmodified visible answer in memory only."""

from . import contract, core, live
from .common import parse_json


def ask(
    target: core.Target,
    endpoint: live.Endpoint,
    key: str,
    prompt: str,
    max_tokens: int = 2048,
    *,
    timeout: int = 90,
) -> tuple[int, str]:
    """Return HTTP status and one complete answer. Zero means no usable HTTP response."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Empty fingerprint prompt")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise ValueError("Invalid fingerprint output limit")
    if type(timeout) is not int or not 1 <= timeout <= 300:
        raise ValueError("Invalid fingerprint timeout")
    body = contract.text_request(target.api, target.model, prompt)
    request = core.Request(target, "fingerprint.json", 1, False, body)
    try:
        reply = live._post(request, endpoint, key, max_tokens, timeout=timeout)
    except Exception:  # noqa: BLE001 - never expose raw transport errors
        # Transport exceptions may contain a URL, a header, or part of the body.
        return 0, ""
    if type(reply.status) is not int or not 100 <= reply.status <= 599:
        return 0, ""
    if reply.status != 200:
        return reply.status, ""
    try:
        if reply.content_type.partition(";")[0].strip().lower() != "application/json":
            return reply.status, ""
        raw = reply.body.decode("utf-8") if isinstance(reply.body, bytes) else reply.body
        data = parse_json(raw)
        if not isinstance(data, dict) or "sse" in data:
            return reply.status, ""
        text = contract.final_text(target.api, data)
        text.encode("utf-8")  # Reject unpaired surrogates before passing text to the detector.
        return reply.status, text
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        return reply.status, ""
