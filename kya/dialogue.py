"""Three stateless turns. The final answer depends on both sides of the history."""

import re
import secrets
from copy import deepcopy

from . import contract as c

_FIRST = "Remember the first tag {}. Choose a six-digit code. Reply with only those six digits."
_SECOND = "Remember the second tag {}. Reply with exactly ACK."
_FINAL = (
    "Repeat the second tag, the six-digit code from your first reply, then the first tag. "
    "Separate them with one space. No other text."
)


def _history(api, body):
    return body[{"responses": "input", "gemini": "contents"}.get(api, "messages")]


def _exchange(api, body, send, next_prompt=None):
    reply = c.decode(api, send(deepcopy(body)), tool=False)
    text = c.final_text(api, reply)
    if next_prompt is not None:
        history = _history(api, body)
        if api == "gemini":
            # Keep native part boundaries and signatures rather than joining the text.
            history.append(reply["candidates"][0]["content"])
            history.append({"role": "user", "parts": [{"text": next_prompt}]})
        else:
            # Plain text input works without provider-side item IDs or hidden state.
            history.append({"role": "assistant", "content": text})
            history.append({"role": "user", "content": next_prompt})
    return text.strip()


def make_check():
    """Share the two tags between compared targets. Never share assistant replies."""
    first = "A-" + secrets.token_hex(4)
    second = "B-" + secrets.token_hex(4)

    def check(api, model, send):
        body = c.text_request(api, model, _FIRST.format(first))
        code = _exchange(api, body, send, _SECOND.format(second))
        c.require(re.fullmatch(r"[0-9]{6}", code), "invalid_dialogue_code")
        c.require(_exchange(api, body, send, _FINAL) == "ACK", "incorrect_value")
        c.require(_exchange(api, body, send) == f"{second} {code} {first}", "wrong_history_answer")

    return check


def demo_reply(request):
    """Use only the supplied history. Missing turns cannot be recovered from local state."""
    from .demo import _text

    api, turn = request.target.api, request.turn
    history = _history(api, request.body)
    c.require(1 <= turn <= 3, "changed_history")
    if api == "gemini":
        c.require("model" not in request.body and "stream" not in request.body, "changed_model")
    else:
        c.require(request.body.get("model") == request.target.model, "changed_model")
        c.require(request.body.get("stream", False) is request.stream, "changed_history")
    roles = ["user", "model" if api == "gemini" else "assistant"] * 2 + ["user"]
    c.require([m["role"] for m in history] == roles[: 2 * turn - 1], "changed_history")
    if api == "responses":
        c.require(
            request.body.get("store") is False and "previous_response_id" not in request.body,
            "changed_store",
        )

    def read(index):
        message = history[index]
        if api == "gemini":
            return "".join(p["text"] for p in message["parts"] if not p.get("thought"))
        return message["content"]

    def tag(index, prefix):
        return c.single(re.findall(rf"\b{prefix}-[0-9a-f]{{8}}\b", read(index)))

    first = tag(0, "A")
    c.require(read(0) == _FIRST.format(first), "changed_history")
    answer = "602914"
    if turn >= 2:
        code = read(1).strip()
        c.require(re.fullmatch(r"[0-9]{6}", code), "changed_history")
        second = tag(2, "B")
        c.require(read(2) == _SECOND.format(second), "changed_history")
        answer = "ACK"
        if turn == 3:
            c.require(read(3).strip() == "ACK" and read(4) == _FINAL, "changed_history")
            answer = f"{second} {code} {first}"
    return _text(api, answer, request.stream)
