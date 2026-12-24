"""Pure plans and bounded API checks. No global client, network or credentials."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from . import contract
from .common import label, parse_json
from .stream import assemble, litellm_stream
from .stream_errors import failure_reason, json_failure_reason, responses_encrypted_only


@dataclass(frozen=True)
class Target:
    name: str
    api: str
    model: str
    stream_profile: str = "strict"
    gateway_chat: bool = False

    def __post_init__(self):
        label(self.name)
        label(self.model)
        if self.api not in contract.APIS:
            raise ValueError("unsupported protocol")
        if type(self.gateway_chat) is not bool or (self.gateway_chat and self.api != "chat"):
            raise ValueError("invalid gateway Chat setting")
        if self.stream_profile != "strict" and not (
            self.stream_profile == "litellm" and self.api in ("chat", "responses")
        ):
            raise ValueError("unsupported stream profile")


@dataclass(frozen=True)
class Request:
    target: Target
    scenario: str
    turn: int
    stream: bool
    body: dict = field(repr=False)


@dataclass(frozen=True)
class Reply:
    status: int
    content_type: str
    body: str | bytes = field(repr=False)


Transport = Callable[[Request], Reply]


def bind_http(post: Callable, *, stream_post: Callable | None = None) -> Transport:
    """Bind an existing, configured HTTP post(json=...) function. No URLs or keys."""
    if not callable(post) or (stream_post is not None and not callable(stream_post)):
        raise TypeError("expected bound HTTP methods")

    def send(request):
        method = stream_post if request.stream and stream_post is not None else post
        response = method(json=request.body)
        mime = next((v for k, v in response.headers.items() if k.lower() == "content-type"), "")
        return Reply(response.status_code, mime, response.content)

    return send


@dataclass(frozen=True)
class Scenario:
    """A trusted Python function with a fixed maximum number of exchanges."""

    name: str
    calls: int
    check: Callable[[str, str, Callable], None] = field(repr=False)
    stream: bool = False
    rejection: bool = False

    def __post_init__(self):
        label(self.name)
        if (
            type(self.calls) is not int
            or self.calls < 1
            or not callable(self.check)
            or type(self.stream) is not bool
            or type(self.rejection) is not bool
            or (self.rejection and (self.stream or self.calls != 1))
        ):
            raise ValueError("invalid scenario")


@dataclass(frozen=True)
class Builtin(Scenario):
    """Only bundled checks have defined capability requirements in the model matrix."""


class _EncryptedContentMismatch(contract.Violation):
    """The visible text probe passed, but the two reasoning snapshots differed."""


def _text(api, model, send, *, no_tools=False):
    expected = "KYA_OK"
    task = f"Reply with exactly {expected}."
    if no_tools:
        req = contract.start(api, model)
        if api == "gemini":
            req["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            req["contents"][0]["parts"][0]["text"] = task
        else:
            req["tool_choice"] = {"type": "none"} if api == "messages" else "none"
            req["input" if api == "responses" else "messages"][0]["content"] = task
    else:
        req = contract.text_request(api, model, task)
    raw = send(req)
    try:
        reply = contract.decode(api, raw, tool=False)
    except contract.Violation as error:
        if (
            api == "responses"
            and str(error) == "invalid_stream"
            and responses_encrypted_only(raw["sse"], expected)
        ):
            raise _EncryptedContentMismatch("invalid_stream") from None
        raise
    if no_tools and api == "messages":
        blocks = reply["content"]
        contract.require(
            not any(b["type"] in ("tool_use", "server_tool_use") for b in blocks), "unexpected_tool_call"
        )
        if reply.get("stop_reason") == "end_turn":
            contract.require(any(b["type"] == "text" for b in blocks), "empty_response")
    contract.finish(api, reply, expected)


def _no_tools(api, model, send):
    _text(api, model, send, no_tools=True)


DEFAULTS = tuple(
    Builtin(name + (".sse" if stream else ".json"), count, check, stream)
    for name, count, check in (("text", 1, _text), ("tool", 2, contract.run), ("no_tool", 1, _no_tools))
    for stream in (False, True)
)


def _schedule(targets, scenarios, catalog):
    names = [target.name for target in targets]
    checks = {case.name: case.calls for case in scenarios}
    if not names or not checks or len(set(names)) != len(names) or len(checks) != len(scenarios):
        raise ValueError("empty or duplicate target/scenario")
    budget = {"targets": names, "scenarios": checks, "max_calls": len(names) * sum(checks.values())}
    profiles = {t.name: t.stream_profile for t in targets if t.stream_profile != "strict"}
    if profiles:
        budget["stream_profiles"] = profiles
    active = {case.name: case for case in scenarios}
    if catalog is None:
        if any(t.gateway_chat for t in targets):
            raise ValueError("gateway Chat requires a catalog")
        return budget, dict.fromkeys(names, active)
    selected, info = {}, {}
    for target in targets:
        info[target.name], selected[target.name] = catalog.allocation(target, scenarios)
    budget.update(
        catalog=catalog.revision,
        by_target=info,
        max_calls=sum(row["max_calls"] for row in info.values()),
    )
    return budget, selected


def plan(targets, scenarios=DEFAULTS, *, catalog=None):
    """Describe the upper bound before touching any supplied transport."""
    return _schedule(tuple(targets), tuple(scenarios), catalog)[0]


def active_targets(plan):
    """Only these endpoints need credentials or optional fingerprint calls."""
    if "by_target" not in plan:
        return plan["targets"]
    return [name for name in plan["targets"] if plan["by_target"][name]["run"]]


class _Unavailable(Exception):
    """Only fixed internal diagnostic codes may be used here."""


def _diagnostic(case, error, fallback):
    """Keep unknown third-party diagnostic text out of the report."""
    code = str(error)
    if any(case is s for s in DEFAULTS) or code in {
        "invalid_arguments",
        "bad_finish",
        "missing_call_id",
        "wrong_tool",
        "wrong_order",
        "wrong_receipt",
        "invalid_stream",
        "http_status",
        "wrong_content_type",
        "upstream_error",
        "upstream_access",
        "upstream_quota",
        "upstream_request",
        "upstream_unknown",
        "wrong_item_count",
        "incorrect_value",
        "schema_mismatch",
        "unexpected_output",
        "unexpected_tool_call",
        "refusal",
        "missing_tool_evidence",
        "expected_rejection",
        "unrelated_rejection",
        "invalid_error",
        "empty_response",
        "changed_history",
        "unknown_protocol",
        "invalid_json_object",
        "bad_role",
        "duplicate_call_id",
        "missing_usage",
        "limit_not_observed",
        "invalid_token_count",
        "invalid_usage",
        "usage_subset",
        "usage_total",
        "empty_input_usage",
        "empty_output_usage",
        "output_limit_exceeded",
        "invalid_dialogue_code",
        "wrong_history_answer",
        "wrong_image_answer",
        "wrong_pdf_answer",
        "missing_reasoning_evidence",
        "invalid_reasoning",
        "unexpected_reasoning",
        "conflicting_reasoning",
    }:
        return code
    return fallback


_REPORT_TYPES = {
    "application/json",
    "text/event-stream",
    "application/vnd.amazon.eventstream",
    "application/octet-stream",
    "application/problem+json",
    "text/html",
    "text/plain",
}


MESSAGES_TOOL_STREAMS = ("tool.sse", "parallel.sse", "refs.sse")
TOOL_INPUT_FORMAT = {
    "object": "В начале блока `tool_use` поле `input` содержит объект",
    "missing": "Предупреждение — в начале блока `tool_use` нет поля `input`",
    "invalid": "Неверный формат поля `input` в начале блока `tool_use`",
}


def _check(target, case, transport, *, skip=None):
    row = {
        "target": target.name,
        "api": target.api,
        "model": target.model,
        "scenario": case.name,
        "calls": 0,
        "http": [],
        "status": "INCONCLUSIVE",
        "reason": None,
    }

    if skip:
        return dict(row, status="SKIPPED", reason=skip)
    if case.stream and target.stream_profile != "strict":
        row["stream_profile"] = target.stream_profile

    def send(body):
        if row["calls"] >= case.calls:
            raise _Unavailable("call_limit")
        row["calls"] += 1
        data = dict(body)
        if case.stream and target.api != "gemini":
            data["stream"] = True
        req = Request(target, case.name, row["calls"], case.stream, data)
        try:
            reply = transport(req)
        except Exception:  # noqa: BLE001 - never expose arbitrary transport exceptions
            # An adapter exception may contain a full URL, response or authorization data.
            raise _Unavailable("transport_error") from None
        if not isinstance(reply, Reply) or type(reply.status) is not int or not 100 <= reply.status <= 599:
            raise _Unavailable("invalid_adapter_reply")
        row["http"].append(reply.status)
        if (
            reply.status in (401, 402, 403, 407, 408, 429)
            or reply.status >= 500
            or 300 <= reply.status < 400
        ):
            raise _Unavailable("http_unavailable")
        if case.rejection:
            contract.require(reply.status in (400, 422), "expected_rejection")
        else:
            contract.require(reply.status == 200, "http_status")
        if not isinstance(reply.content_type, str) or not isinstance(reply.body, (str, bytes)):
            raise _Unavailable("invalid_adapter_reply")
        mime = reply.content_type.partition(";")[0].strip().lower()
        expected = "text/event-stream" if case.stream else "application/json"
        if mime != expected:
            row["content_type"] = {
                "turn": req.turn,
                "expected": expected,
                "actual": mime if mime in _REPORT_TYPES else ("other" if mime else "missing"),
            }
            raise contract.Violation("wrong_content_type")
        raw = reply.body.decode("utf-8") if isinstance(reply.body, bytes) else reply.body
        if case.stream:
            if (
                target.api == "messages"
                and isinstance(case, Builtin)
                and case.name in MESSAGES_TOOL_STREAMS
                and req.turn == 1
            ):
                # Decode once. The normal tool contract still checks arguments, IDs and turn two.
                try:
                    return assemble(
                        "messages",
                        mime,
                        raw,
                        parallel=case.name == "parallel.sse",
                        input_report=row,
                        allow_text=data.get("tool_choice", {}).get("type") == "auto",
                    )
                except (ValueError, OverflowError):
                    raise contract.Violation(
                        failure_reason(target.api, raw, allow_missing_input=True)
                    ) from None
            if target.stream_profile == "litellm":
                try:
                    raw, notes = litellm_stream(target.api, raw)
                except (
                    AttributeError,
                    IndexError,
                    KeyError,
                    TypeError,
                    ValueError,
                    RecursionError,
                    OverflowError,
                ):
                    raise contract.Violation(failure_reason(target.api, raw)) from None
                for note in notes:
                    row.setdefault("stream_adjustments", []).append({"turn": row["calls"], "kind": note})
            return {"content_type": mime, "sse": raw}
        parsed = parse_json(raw)
        contract.require(isinstance(parsed, dict) and "sse" not in parsed, "invalid_json_object")
        if not case.rejection and parsed.get("error") is not None:
            raise contract.Violation(json_failure_reason(target.api, parsed))
        return parsed

    try:
        outcome = case.check(target.api, target.model, send)
        if outcome is not None:
            raise _Unavailable("invalid_check_result")
        if not row["calls"]:
            raise _Unavailable("no_requests")
        row["status"] = "PASS"
    except _Unavailable as error:
        row["reason"] = str(error)
    except contract.Inconclusive as error:
        row["reason"] = _diagnostic(case, error, "insufficient_evidence")
    except contract.Violation as error:
        row["status"] = "FAIL"
        row["reason"] = _diagnostic(case, error, "custom_check_failed")
        if isinstance(error, _EncryptedContentMismatch):
            row.update(functional_status="PASS", stream_difference="reasoning_encrypted_content")
        if isinstance(error, contract.LiteLLMFraming) and target.stream_profile == "strict":
            row["stream_profile_hint"] = "litellm"
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError):
        row.update(status="FAIL", reason="malformed_response")
    return row


def run_suite(
    targets,
    transports: Mapping[str, Transport],
    *,
    max_calls: int,
    scenarios=DEFAULTS,
    reference: str | None = None,
    catalog=None,
):
    """Run the same cases across endpoints. Reports contain only controlled metadata."""
    targets, scenarios = tuple(targets), tuple(scenarios)
    budget, selected = _schedule(targets, scenarios, catalog)
    if type(max_calls) is not int or budget["max_calls"] > max_calls:
        raise ValueError("call limit below plan")
    if any(selected[t.name] and not callable(transports.get(t.name)) for t in targets):
        raise ValueError("missing transport")
    if reference is not None and reference not in budget["targets"]:
        raise ValueError("missing reference")
    rows = []
    for case in scenarios:
        batch = {}
        for target in targets:
            name = target.name
            active = selected[name].get(case.name)
            if active is None:
                reason = budget["by_target"][name]["skip"][case.name]
                batch[name] = _check(target, case, None, skip=reason)
            else:
                batch[name] = _check(target, active, transports[name])
        if reference is not None:
            ctrl = batch[reference]
            for name, row in batch.items():
                if name == reference:
                    continue
                if "SKIPPED" in (row["status"], ctrl["status"]) or any(
                    row.get(k) != ctrl.get(k) for k in ("model", "api", "stream_profile")
                ):
                    row["comparison"] = "NOT_COMPARABLE"
                elif ctrl["status"] != "PASS" or row["status"] == "INCONCLUSIVE":
                    row["comparison"] = "INCONCLUSIVE"
                else:
                    row["comparison"] = "PASS" if row["status"] == "PASS" else "CANDIDATE_FAILED"
        rows.extend(batch.values())
    return {"plan": budget, "reference": reference, "calls": sum(r["calls"] for r in rows), "rows": rows}
