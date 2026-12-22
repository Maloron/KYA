"""Opt-in native protocol checks. The six default cases keep their original call budget."""

import re
from copy import deepcopy

from jsonschema import Draft202012Validator

from . import contract as c
from .common import parse_json
from .core import DEFAULTS, Builtin
from .usage import LIMIT_FIELDS


def _structured(api, model, send):
    body = c.text_request(
        api, model, "Return the order T-42 with delivery pickup as JSON. Use order_id and options.delivery."
    )
    schema = deepcopy(c.SCHEMA)
    fmt = {"name": "order", "strict": True, "schema": schema}
    if api == "chat":
        body["response_format"] = {"type": "json_schema", "json_schema": fmt}
    elif api == "responses":
        body["text"] = {"format": {"type": "json_schema", **fmt}}
    elif api == "messages":
        body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    else:
        body["generationConfig"] = {"responseMimeType": "application/json", "responseJsonSchema": schema}
    text = c.final_text(api, c.decode(api, send(body), tool=False))
    try:
        obj = parse_json(text)
    except ValueError:
        raise c.Violation("schema_mismatch") from None
    c.require(c.VALIDATOR.is_valid(obj), "schema_mismatch")
    c.require(obj == c.ORDER, "incorrect_value")


def _tool_schema(api, body):
    tool = body["tools"][0]
    if api == "chat":
        return tool["function"]["parameters"]
    if api == "messages":
        return tool["input_schema"]
    if api == "responses":
        return tool["parameters"]
    return tool["functionDeclarations"][0]["parametersJsonSchema"]


def _refs(api, model, send):
    body = c.start(api, model)
    schema = _tool_schema(api, body)
    schema["$defs"] = {"options": schema["properties"]["options"]}
    schema["properties"]["options"] = {"$ref": "#/$defs/options"}
    # Only local definitions in a trusted, fixed test schema.
    c.require(Draft202012Validator(schema).is_valid(c.ORDER), "schema_mismatch")
    c.tool_roundtrip(api, body, send)


def _choice(api, model, send, *, required):
    body = c.start(api, model)
    if api == "messages":
        body["tool_choice"] = {"type": "any" if required else "auto"}
    elif api == "gemini":
        body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY" if required else "AUTO"}}
    else:
        body["tool_choice"] = "required" if required else "auto"

    c.tool_roundtrip(api, body, send, optional=not required)


def _auto(api, model, send):
    _choice(api, model, send, required=False)


def _required(api, model, send):
    _choice(api, model, send, required=True)


def _reject_limit(api, model, send):
    body = c.text_request(api, model, "Reply OK.")
    key = LIMIT_FIELDS[api]
    config = body.setdefault("generationConfig", {}) if api == "gemini" else body
    config[key] = -1
    reply = send(body)
    error = reply.get("error")
    c.require(
        isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"].strip(),
        "invalid_error",
    )
    kind = error.get("status" if api == "gemini" else "type")
    c.require(isinstance(kind, str) and kind.strip(), "invalid_error")
    # An unrelated refusal (e.g. unknown model) is not evidence that the limit was checked.
    param = error.get("param")
    message = error["message"].lower()
    allowed = {key.lower()}
    if api == "gemini":
        allowed.update(
            {"max_output_tokens", "generationconfig.maxoutputtokens", "generation_config.max_output_tokens"}
        )
    if param is None:
        fields = re.findall(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*", message)
    else:
        fields = [param.lower()] if isinstance(param, str) else []
    exact = bool(allowed.intersection(fields))
    reason = f"{kind} {error.get('code', '')} {message}".lower()
    different = re.search(
        r"unsupported|not support|unknown|unrecognized|extra.forbidden|not permitted|quota|rate.limit|billing",
        reason,
    )
    range_error = re.search(
        r"greater than|\bpositive\b|at least|minimum|out.of.range|too.small|>=|below.min|non.negative",
        reason,
    )
    if not exact or different or not range_error:
        raise c.Inconclusive("unrelated_rejection")


def scenarios():
    from . import dialogue, media, parallel, reasoning, usage

    # Build each fixture once. Both encodings and all targets receive the same challenge.
    paired = (
        ("image", 1, media.make_check("image")),
        ("pdf", 1, media.make_check("pdf")),
        ("dialogue", 3, dialogue.make_check()),
    )
    return (
        DEFAULTS
        + (
            Builtin("structured.json", 1, _structured),
            Builtin("structured.sse", 1, _structured, stream=True),
            Builtin("refs.json", 2, _refs),
            Builtin("refs.sse", 2, _refs, stream=True),
            Builtin("auto.json", 2, _auto),
            Builtin("required.json", 2, _required),
            Builtin("parallel.json", 2, parallel.check),
            Builtin("parallel.sse", 2, parallel.check, stream=True),
            Builtin("usage.json", 1, usage.usage),
            Builtin("limit.json", 1, usage.limit),
            Builtin("reject_limit.json", 1, _reject_limit, rejection=True),
            Builtin("reasoning.json", 1, reasoning.enabled),
            Builtin("reasoning.sse", 1, reasoning.enabled_stream, stream=True),
            Builtin("reasoning_off.json", 1, reasoning.disabled),
            Builtin("reasoning_off.sse", 1, reasoning.disabled_stream, stream=True),
        )
        + tuple(
            Builtin(name + (".sse" if stream else ".json"), count, check, stream)
            for name, count, check in paired
            for stream in (False, True)
        )
    )


PROFILES = ("basic", "extended")


def profile(name="basic"):
    """Pick the core or extended set of checks."""
    if name == "basic":
        return DEFAULTS
    if name == "extended":
        return scenarios()
    raise ValueError("unknown scenario profile")
