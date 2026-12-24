"""An opaque Responses mismatch must neither pass the wire check nor mask a broken answer."""

import json
from types import SimpleNamespace

import pytest

from kya import billing, contract, core, demo, live, monitor, service_checks


def _frames(text="KYA_OK"):
    item = {"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "private-first"}
    reply = demo._text("responses", text, False)
    reply["output"].insert(0, dict(item, encrypted_content="private-final"))
    return [
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {
            "type": "response.output_text.delta",
            "output_index": 1,
            "content_index": 0,
            "item_id": "msg_2",
            "delta": text,
        },
        {"type": "response.completed", "response": reply},
    ]


def _run(frames, name="text.sse", profile="strict", suffix=""):
    target = core.Target("candidate", "responses", "sample", profile)
    case = next(c for c in core.DEFAULTS if c.name == name)
    wire = demo._sse("responses", frames)["sse"] + suffix
    calls = []

    def send(request):
        calls.append(request)
        return core.Reply(200, "text/event-stream", wire)

    report = core.run_suite([target], {target.name: send}, scenarios=[case], max_calls=case.calls)
    assert len(calls) == report["calls"] == 1
    row = report["rows"][0]
    live._explain(row)
    assert "private-" not in json.dumps(row)
    return row


def test_distinct_json_types_are_a_second_mismatch():
    frames = _frames()
    frames[0]["item"]["extra_field"] = False
    frames[-1]["response"]["output"][0]["extra_field"] = 0
    assert "functional_status" not in _run(frames)


@pytest.mark.parametrize("name", ["text.sse", "no_tool.sse"])
def test_visible_text_only_passes_separate_check(name):
    frames = _frames()
    with pytest.raises(contract.Violation, match="invalid_stream"):
        contract.decode("responses", demo._sse("responses", frames), tool=False)
    row = _run(frames, name)
    assert row["status"] == "FAIL" and row["reason"] == "invalid_stream"
    assert row["functional_status"] == "PASS"
    assert row["stream_difference"] == "reasoning_encrypted_content"
    assert "response.output_item.done" in row["hint"] and "response.completed" in row["hint"]


@pytest.mark.parametrize("side", ["first", "final"])
@pytest.mark.parametrize("value", [None, "", " ", 0, {}, [], "absent"])
def test_missing_or_malformed_encrypted_content_is_not_a_value_change(side, value):
    frames = _frames()
    item = frames[0]["item"] if side == "first" else frames[-1]["response"]["output"][0]
    if value == "absent":
        del item["encrypted_content"]
    else:
        item["encrypted_content"] = value
    row = _run(frames)
    assert row["status"] == "FAIL"
    assert "functional_status" not in row and "stream_difference" not in row


@pytest.mark.parametrize(
    "problem", ["id", "summary", "delta", "missing", "text", "incomplete", "type", "extra"]
)
def test_other_mismatches_are_not_hidden(problem):
    frames = _frames("wrong" if problem == "text" else "KYA_OK")
    if problem == "id":
        frames[0]["item"]["id"] = "other"
    elif problem == "summary":
        frames[0]["item"]["summary"] = [{"type": "summary_text", "text": "other"}]
    elif problem == "delta":
        frames[1]["delta"] = "other"
    elif problem == "missing":
        del frames[1]
    elif problem == "incomplete":
        frames[-1]["response"]["status"] = "incomplete"
    elif problem == "type":
        frames[0]["item"]["type"] = "message"
    elif problem == "extra":
        frames.append({"type": "error"})
    row = _run(frames)
    assert row["status"] == "FAIL"
    assert "functional_status" not in row and "stream_difference" not in row


def test_equal_values_pass_and_tools_do_not_get_a_text_verdict():
    frames = _frames()
    frames[0]["item"]["encrypted_content"] = "private-final"
    row = _run(frames)
    assert row["status"] == "PASS" and "stream_difference" not in row
    tool = _run(_frames(), "tool.sse")
    assert tool["status"] == "FAIL" and "functional_status" not in tool


def test_suffix_is_only_removed_in_the_selected_profile():
    suffix = "data: [DONE]\n\n"
    assert "functional_status" not in _run(_frames(), suffix=suffix)
    row = _run(_frames(), profile="litellm", suffix=suffix)
    assert row["status"] == "FAIL" and row["functional_status"] == "PASS"
    assert row["stream_adjustments"] == [{"turn": 1, "kind": "responses_done_suffix"}]


def test_daily_check_preserves_the_strict_and_functional_results():
    cost = billing.sum_usd(["0.001"])
    step = {"kind": "daily", "cases": ["text.sse"], "calls": 1, "runs": 1, "usd": cost}
    event = {
        "kind": "daily",
        "api": "responses",
        "model": "sample",
        "target": "one",
        "calls": 1,
        "steps": [step],
        "usd": cost,
    }
    reply = core.Reply(200, "text/event-stream", demo._sse("responses", _frames())["sse"])
    result = service_checks.execute(event, SimpleNamespace(send=lambda *args, **kwargs: reply))
    row = result["steps"][0]["rows"][0]
    assert result["status"] == row["status"] == "FAIL"
    assert row["functional_status"] == "PASS" and row["stream_difference"] == "reasoning_encrypted_content"


def test_monitor_emits_stream_diagnostic_with_connection_phases(monkeypatch):
    p = SimpleNamespace(
        name="candidate",
        target=core.Target("candidate", "responses", "sample"),
        case=next(c for c in core.DEFAULTS if c.name == "text.sse"),
        audit=None,
        include_usage=True,
        timeout=30,
        tokens=128,
        endpoint=None,
    )
    wire = demo._sse("responses", _frames())["sse"]

    def fake(*args, timing, **kwargs):
        timing.started, timing.sent, timing.headers, timing.ended = 0, 0.1, 0.3, 0.9
        return core.Reply(200, "text/event-stream", wire)

    monkeypatch.setattr(live, "_post", fake)
    import time

    result = monitor._measure(p, "fixture", int(time.time()), None)
    assert result["functional_status"] == "PASS" and result["reason"] == "invalid_stream"
    assert result["phases"] == [{"connect_and_send_ms": 100, "wait_headers_ms": 200, "receive_ms": 600}]
    assert "private-" not in json.dumps(result)
