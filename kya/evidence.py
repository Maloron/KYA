"""Cross-check API rows against the live plan before attributing evidence to either side."""

from . import baseline, catalog, core, dubias, reasoning
from .baseline import _check
from .live import FIXED, MAX_TRANSIENT_FAILURES, TRANSIENT_HTTP


def validate_plan(report):
    """Verify both sides, including skipped rows and the stop rule of live._Session."""
    plan = report["plan"]
    _check(plan["targets"] in (["reference"], ["candidate"], ["reference", "candidate"]))
    _check(("catalog" in plan) == ("by_target" in plan))
    _check(("route_tag" in report["run"]) == ("route_hash" in report["run"]))
    active = core.active_targets(plan)
    _check(active and isinstance(report["rows"], list))
    cases = plan["scenarios"]
    _check(len(report["rows"]) == len(cases) * len(plan["targets"]))
    _check(all(type(n) is int for n in cases.values()))
    limits = set()
    for name, cap in report["limits"].items():
        group = name.partition(".")[0]
        if group in FIXED:
            _check(cap == FIXED[group])
        else:
            limits.add(cap)
    _check(len(limits) <= 1)
    fp = plan.get("fingerprint")
    if "fingerprint" in plan:
        _check(type(fp["available"]) is bool and type(fp["max_calls"]) is int)
        _check(type(fp["max_tokens"]) is int and 1 <= fp["max_tokens"] <= 8192)
        _check(not limits or limits == {fp["max_tokens"]})
    else:
        _check("scores" not in report and "fingerprint_skipped" not in report)
    budget = fp["max_calls"] if fp is not None else 0
    stops = set()
    checks = {}
    for side in plan["targets"]:
        if side in active:
            _, _, checks[side] = baseline._observation(report, side)
        info = plan.get("by_target", {}).get(side)
        selected = cases.keys()
        if info is not None:
            _check(info["model"] == report["model"] and info["api"] == report["api"])
            if "chat_policy" in info:
                _check(
                    report["api"] == "chat"
                    and info["chat_policy"] in ("gateway_only", "gateway_tools", "tools_effort_none")
                )
            _check(info["skip"].keys() <= selected and isinstance(info["run"], list))
            selected = selected - info["skip"].keys()
            if "gateway_chat" in info:
                _check(side == "candidate" and report["api"] == "chat" and info["gateway_chat"] is True)
            elif info.get("chat_policy") == "gateway_only":
                _check(not selected)
            elif info.get("chat_policy") == "gateway_tools":
                _check(not any(catalog.uses_tools(k) for k in selected))
            if any(k.startswith(("reasoning.", "reasoning_off.")) for k in selected):
                _check(report["api"] in reasoning.MODE_APIS.get(info["mode"], ()))
                if any(k.startswith("reasoning_off.") for k in selected):
                    _check(info["mode"] not in ("level", "level_high"))
            _check(set(info["run"]) == selected and len(info["run"]) == len(selected))
            _check(type(info["max_calls"]) is int and info["max_calls"] == sum(cases[k] for k in selected))
        budget += sum(cases[k] for k in selected)
        stopped = False
        transient_streak = 0
        for row in report["rows"]:
            if row["target"] != side:
                continue
            _check(row["model"] == report["model"] and row["api"] == report["api"])
            if row["status"] == "PASS":
                _check("content_type" not in row and "stream_profile_hint" not in row)
            if "stream_adjustments" in row:
                _check(row["scenario"].endswith(".sse") and row["stream_profile"] == "litellm")
            calls, codes = row["calls"], row["http"]
            if row["scenario"] not in selected or stopped:
                _check(row["status"] == "SKIPPED" and type(calls) is int and calls == 0 and codes == [])
                continue
            if transient_streak > 0 and row["status"] == "SKIPPED" and row.get("reason") == "target_stopped":
                _check(type(calls) is int and calls == 0 and codes == [])
                stopped = True
                continue
            _check(calls > 0 and 0 <= calls - len(codes) <= 1 and all(c == 200 for c in codes[: calls - 1]))
            if len(codes) < calls or codes[-1] in TRANSIENT_HTTP:
                transient_streak += 1
                if transient_streak >= MAX_TRANSIENT_FAILURES:
                    stopped = True
            elif codes[-1] not in (200, 400, 422):
                stopped = True
            else:
                transient_streak = 0
        if stopped or transient_streak > 0:
            stops.add(side)
    _check(type(plan["max_calls"]) is int and plan["max_calls"] == budget)
    if fp is not None:
        summary = dubias.summarize(report)
        if fp["available"]:
            tag = report["run"].get("route_tag", "candidate")
            _check({tag if side == "candidate" else side for side in stops} == set(summary["skipped"]))
    return checks
