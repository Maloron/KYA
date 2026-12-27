"""Execute a single cadence event. Only the embedding host can provide I/O."""

from copy import copy
from time import perf_counter_ns

from . import billing, cadence_run, core, demo, dubias, fingerprint_api, fingerprint_flow, identity, quality
from .common import parse_json
from .fingerprint import Detector
from .stream_errors import _reason, json_failure_reason


def _validate(event):
    """Check all step limits before the first exchange, including the last series."""
    target = core.Target(event["target"], event["api"], identity._model(event["model"]))
    steps = event["steps"]
    kinds = {
        "daily": ["daily"],
        "weekly": ["api", "quality", "dubias"],
        "onboarding": ["api", "quality", "dubias"],
    }[event["kind"]]
    if [s["kind"] for s in steps] != kinds:
        raise ValueError
    for step in steps:
        kind, names = step["kind"], step["cases"]
        runs = 1
        if kind == "dubias":
            runs = identity.MIN_RUNS if step["usd"] != "0" else 0
            calls = runs * fingerprint_flow.SAMPLES
            if names != [] or step["samples_per_run"] != fingerprint_flow.SAMPLES:
                raise ValueError
        elif kind == "quality":
            calls = len(quality.TASKS)
            if names != ["quality.json"]:
                raise ValueError
        else:
            if not isinstance(names, list) or not names or len(set(names)) != len(names):
                raise ValueError
            if kind == "daily" and names not in (["text.json"], ["text.sse"]):
                raise ValueError
            calls = sum(cadence_run._CASES[name].calls for name in names)
        if type(step["runs"]) is not int or step["runs"] != runs:
            raise ValueError
        if type(step["calls"]) is not int or calls != step["calls"]:
            raise ValueError
        if bool(calls) != bool(billing._units(step["usd"])):
            raise ValueError
        if "max_tokens" in step:
            cap = step["max_tokens"]
            if kind not in ("api", "dubias") or not calls or type(cap) is not int or not 1 <= cap <= 8192:
                raise ValueError
        if "blocks" in event and event["blocks"][kind] != {"calls": calls, "usd": step["usd"]}:
            raise ValueError
    if type(event["calls"]) is not int or event["calls"] != sum(s["calls"] for s in steps):
        raise ValueError
    if event["usd"] != billing.sum_usd(s["usd"] for s in steps):
        raise ValueError
    return target


def _elapsed(start):
    return round((perf_counter_ns() - start) / 1_000_000, 3)


class DispatchCancelled(Exception):
    """Host guard refused an exchange before reaching the transport."""


class _Meter:
    """Count dispatches even on exceptions. Neither retries nor unused calls carry over."""

    def __init__(self, limit):
        self.limit = limit
        self.times = []
        self.cancelled = False

    def call(self, method, *args, **kwargs):
        if len(self.times) >= self.limit or not callable(method):
            raise ValueError
        timing = {}
        self.times.append(timing)
        start = perf_counter_ns()
        try:
            return method(*args, **kwargs)
        except DispatchCancelled:
            self.cancelled = True
            self.times.pop()
            raise
        finally:
            timing["elapsed_ms"] = _elapsed(start)


def _status(statuses):
    if "FAIL" in statuses:
        return "FAIL"
    return "PASS" if all(s == "PASS" for s in statuses) else "INCOMPLETE"


def _stop_reason(http, reason=None):
    code = http[-1] if http else None
    if code in (401, 403, 407) or reason == "upstream_access":
        return "access"
    if code in (402, 429) or reason == "upstream_quota":
        return "quota"
    if reason == "transport_error":
        return "transport_error"
    if code not in (200, 400, 422) or reason in ("upstream_error", "invalid_adapter_reply"):
        return "unavailable"
    return None


def _json_stop(request, reply):
    # A provider may return an error object even for SSE and for expected rejections.
    if not isinstance(reply, core.Reply) or reply.status not in (200, 400, 422):
        return None
    raw = reply.body
    if not isinstance(raw, (str, bytes)) or raw.lstrip()[:1] not in ("{", b"{"):
        return None
    try:
        body = parse_json(raw)
        if not isinstance(body.get("error"), dict):
            return None
        reason = json_failure_reason(request.target.api, body)
        error = body["error"]
        if reason == "upstream_unknown" and set(body) == {"error"} and "message" not in error:
            # A bare code is enough to stop spending, not to make an identity assertion.
            reason = _reason(error.get("code"), error.get("type"), error.get("status"))
        return _stop_reason([reply.status], reason)
    except (TypeError, ValueError, RecursionError, OverflowError):
        return None


_TRANSIENT_REASONS = {"transport_error", "unavailable"}


def _api(target, plan, adapter, meter, out, cases, *, max_transient_failures=1):
    grading = plan["kind"] == "quality"
    marks, format_warnings = {}, {}
    rows = out["rows"] = []
    cap = plan.get("max_tokens", 256 if plan["kind"] in ("quality", "daily") else 2048)
    blocked = None
    json_stop = None
    transient_streak = 0

    def send(request):
        nonlocal json_stop
        if adapter is None:
            return meter.call(quality.simulated if grading else demo.transport, request)
        reply = meter.call(adapter.send, request, max_tokens=cap)
        tokens = getattr(reply, "output_tokens", None)
        if type(tokens) is int and 0 <= tokens <= 8192:
            meter.times[-1]["output_tokens"] = tokens
        if request.stream:
            ttft = getattr(reply, "ttft_ms", None)
            if type(ttft) in (float, int) and 0 <= ttft <= meter.times[-1]["elapsed_ms"]:
                meter.times[-1]["ttft_ms"] = ttft
        json_stop = _json_stop(request, reply)
        return reply

    for name in plan["cases"]:
        if blocked:
            rows.append({"scenario": name, "status": "SKIPPED", "calls": 0})
            continue
        json_stop = None
        case = quality.scenario(name, marks, format_warnings=format_warnings) if grading else cases[name]
        before = len(meter.times)
        result = core.run_suite(
            [target], {target.name: send}, scenarios=[case], max_calls=plan["calls"] - before
        )
        row = result["rows"][0]
        stop_reason = (
            "dispatch_cancelled" if meter.cancelled else json_stop or _stop_reason(row["http"], row["reason"])
        )
        item = {key: row[key] for key in ("scenario", "status", "reason", "http")}
        for key in (
            "stream_profile",
            "tool_input_format",
            "stream_adjustments",
            "content_type",
            "reasoning_encrypted_mismatch",
        ):
            if key in row:
                item[key] = row[key]
        item["calls"] = len(meter.times) - before
        if stop_reason:
            item.update(status="INCOMPLETE", reason=stop_reason)
            if stop_reason in _TRANSIENT_REASONS and not meter.cancelled:
                transient_streak += 1
                if transient_streak >= max_transient_failures:
                    blocked = stop_reason
            else:
                blocked = stop_reason
        else:
            transient_streak = 0
        rows.append(item)
    if grading:
        out["score"] = quality.score(marks, format_warnings=format_warnings)
    out["status"] = _status([row["status"] for row in rows])
    return blocked


class _Synthetic:
    """Exercise all three exchanges and the scorer boundary without any identity evidence."""

    def bank_model(self, model):
        return "synthetic"

    def challenges(self):
        return [f"probe-{i}" for i in range(fingerprint_flow.SAMPLES)]

    def ask(self, target, prompt, *, max_tokens):
        return 200, "sample-" + prompt

    def analyze(self, samples, *, tag, model):
        if samples != ["sample-" + prompt for prompt in self.challenges()]:
            raise ValueError
        return {
            "tag": tag,
            "model": "synthetic",
            "decision": "scored",
            "used": len(samples),
            "top": "synthetic",
            "rank": 1,
            "confidence": None,
        }


def _fingerprint(target, plan, adapter, meter, out, capture):
    synthetic = adapter is None
    detector = _Synthetic() if synthetic else adapter.detector
    # Detector.challenges stores the expected counts until analyze. Keep them private to this job.
    if isinstance(detector, Detector):
        detector = copy(detector)
    if not synthetic and (detector is None or not detector.supports(target.model)):
        out["status"] = "NO_COVERAGE"
        return
    ask = detector.ask if synthetic else adapter.ask
    cap = plan.get("max_tokens", fingerprint_flow.DEFAULT_DUBIAS_MAX_TOKENS)

    def exchange(prompt):
        status, text = meter.call(ask, target, prompt, max_tokens=cap)
        if (
            type(status) is not int
            or not (status == 0 or 100 <= status <= 599)
            or not isinstance(text, str)
        ):
            raise ValueError
        reason = None if synthetic else getattr(adapter, "last_unscored_reason", None)
        if reason in fingerprint_api.UNSCORED_REASONS:
            return status, text, reason
        return status, text

    for _ in range(plan["runs"]):
        if capture:
            capture.start_series(detector, cap)
        raw = fingerprint_flow.series(
            detector, detector.challenges(), model=target.model, tag=target.name, ask=exchange
        )
        row = dubias._row(raw)
        if row["tag"] != target.name or row["model"] != detector.bank_model(target.model):
            raise ValueError
        item = {"http": raw["statuses"], "decision": "simulated" if synthetic else row["decision"]}
        if not synthetic and raw.get("unscored_reason"):
            item["unscored_reason"] = raw["unscored_reason"]
        if row["decision"] != "scored":
            out["series"].append(item)
            out.update(status="INCOMPLETE", reason=_stop_reason(raw["statuses"]) or "unscored")
            break
        if not synthetic:
            leader = identity._model(row["top"])
            if detector.bank_model(leader) != leader:
                raise ValueError
            item.update(leader=leader, rank=row["rank"])
            if capture:
                capture.record_series(raw)
        out["series"].append(item)
        out["scored"] += 1
    if out["scored"] == plan["runs"]:
        out["status"] = "PASS"
        leaders = {s.get("leader") for s in out["series"]}
        if len(leaders) == 1:
            out["leader"] = leaders.pop()
        if not synthetic:
            out["ranking"] = (
                "MIXED"
                if not out["leader"]
                else (
                    "CLAIM_LEADS"
                    if out["leader"] == detector.bank_model(target.model)
                    else "RECHECK_IDENTITY"
                )
            )


def execute(event, adapter=None, *, capture=None, max_transient_failures=1):
    """Run one cadence_run.tasks() entry. PASS concerns execution, never authenticity.

    A trusted host supplies send(request, *, max_tokens) -> core.Reply, with optional
    ttft_ms for streams. Keep fixed probe limits in the request body. For Dubias,
    provide detector (fingerprint.Detector interface) and ask(target, prompt, *,
    max_tokens) -> (HTTP status or 0, text). One dispatch must mean one exchange.
    No host adapter is loaded from the plan or environment.
    """
    start = perf_counter_ns()
    mode = "simulation" if adapter is None else "adapter"
    result = {"mode": mode, "calls": 0, "steps": [], "status": "INCOMPLETE"}
    try:
        target = _validate(event)
        cases = cadence_run._CASES
        if capture:
            target, cases = capture.select(target, event["steps"][0])
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return dict(result, reason="invalid_plan", elapsed_ms=_elapsed(start))
    blocked = None
    for plan in event["steps"]:
        step_start = perf_counter_ns()
        meter = _Meter(plan["calls"])
        out = {"kind": plan["kind"], "status": "SKIPPED", "timings": meter.times}
        if plan["kind"] == "dubias":
            out.update(scored=0, leader=None, series=[], identity="NOT_EVALUATED")
        try:
            if not plan["calls"]:
                out["status"] = "NO_COVERAGE"
            elif not blocked and plan["kind"] == "dubias":
                _fingerprint(target, plan, adapter, meter, out, capture)
            elif not blocked:
                blocked = _api(
                    target, plan, adapter, meter, out, cases, max_transient_failures=max_transient_failures
                )
                if capture and plan["kind"] == "api":
                    capture.record_api(plan, out)
        except DispatchCancelled:
            blocked = "dispatch_cancelled"
            out["status"] = "INCOMPLETE"
        except Exception:  # noqa: BLE001 - host errors may contain secrets or raw samples
            blocked = "adapter_error" if adapter is not None else "simulation_error"
            out["status"] = "INCOMPLETE"
        if blocked and plan["calls"]:
            out["reason"] = result["reason"] = blocked
        elif "reason" in out:
            result["reason"] = out["reason"]
        out.update(calls=len(meter.times), elapsed_ms=_elapsed(step_start))
        if out["status"] == "PASS" and out["calls"] != plan["calls"]:
            out["status"] = "INCOMPLETE"
        result["calls"] += out["calls"]
        result["steps"].append(out)
    active = [s["status"] for s, p in zip(result["steps"], event["steps"]) if p["calls"]]
    result.update(status=_status(active), elapsed_ms=_elapsed(start))
    return result
