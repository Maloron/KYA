"""Send one detector prompt. Keep the unmodified visible answer in memory only."""

from . import contract, core, live
from .common import parse_json

UNSCORED_REASONS = (
    "http_error",
    "wrong_content_type",
    "truncated_max_tokens",
    "empty_visible_text",
    "parse_error",
    "detector_error",
    "unscorable",
    "not_model",
    "invalid_call",
)


def _is_truncated(api: str, data: dict) -> bool:
    if api == "chat":
        choices = data.get("choices")
        return isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict) and choices[0].get("finish_reason") == "length"
    if api == "messages":
        return data.get("stop_reason") == "max_tokens"
    if api == "responses":
        inc = data.get("incomplete_details")
        return data.get("status") == "incomplete" or (isinstance(inc, dict) and inc.get("reason") == "max_output_tokens")
    if api == "gemini":
        cands = data.get("candidates")
        return isinstance(cands, list) and len(cands) == 1 and isinstance(cands[0], dict) and cands[0].get("finishReason") == "MAX_TOKENS"
    return False


def _record(diagnostic, reason: str) -> None:
    if diagnostic is not None:
        diagnostic["unscored_reason"] = reason


def ask(
    target: core.Target,
    endpoint: live.Endpoint,
    key: str,
    prompt: str,
    max_tokens: int = 2048,
    *,
    timeout: int = 90,
    diagnostic: dict | None = None,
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
        _record(diagnostic, "http_error")
        return 0, ""
    if type(reply.status) is not int or not 100 <= reply.status <= 599:
        _record(diagnostic, "http_error")
        return 0, ""
    if reply.status != 200:
        _record(diagnostic, "http_error")
        return reply.status, ""
    try:
        if reply.content_type.partition(";")[0].strip().lower() != "application/json":
            _record(diagnostic, "wrong_content_type")
            return reply.status, ""
        raw = reply.body.decode("utf-8") if isinstance(reply.body, bytes) else reply.body
        data = parse_json(raw)
        if not isinstance(data, dict) or "sse" in data:
            _record(diagnostic, "parse_error")
            return reply.status, ""
        if data.get("error") is not None:
            _record(diagnostic, "http_error")
            return reply.status, ""
        if _is_truncated(target.api, data):
            _record(diagnostic, "truncated_max_tokens")
            return reply.status, ""
        text = contract.final_text(target.api, data)
        text.encode("utf-8")  # Reject unpaired surrogates before passing text to the detector.
        return reply.status, text
    except contract.Violation as err:
        code = str(err)
        if code == "empty_response":
            _record(diagnostic, "empty_visible_text")
        elif code == "upstream_error":
            _record(diagnostic, "http_error")
        else:
            _record(diagnostic, "parse_error")
        return reply.status, ""
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        _record(diagnostic, "parse_error")
        return reply.status, ""


_DEFAULT_ASK = ask
