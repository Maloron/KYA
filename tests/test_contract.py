import json
from types import SimpleNamespace

import pytest

from kya import contract as c
from kya import demo, dubias
from kya.__main__ import main


@pytest.mark.parametrize("api", c.APIS)
def test_round_trip_returns_new_receipt_and_keeps_real_id(api):
    a, b = demo.simulate(api), demo.simulate(api)
    assert a["receipt"] != b["receipt"]
    assert c.replay(a)["status"] == "PASS"
    a["final"] = b["final"]
    with pytest.raises(c.Violation, match="wrong_receipt"):
        c.replay(a)


@pytest.mark.parametrize("api", ["chat", "messages"])
def test_streamed_tool_call_and_wrong_mime(api):
    doc = demo.simulate(api, True)
    assert c.replay(doc)["stream_first"]
    doc["first"]["content_type"] = "application/vnd.amazon.eventstream"
    with pytest.raises(c.Violation, match="invalid_stream"):
        c.replay(doc)


def test_openai_responses_uses_call_id_and_reasoning():
    doc = demo.simulate("responses")
    doc["first"]["error"] = doc["final"]["error"] = None
    assert c.replay(doc)["status"] == "PASS"
    history = doc["second_request"]["input"]
    assert history[1]["type"] == "reasoning"
    history[-1]["call_id"] = history[-2]["id"]
    with pytest.raises(c.Violation, match="changed_history"):
        c.replay(doc)


def test_gemini_lost_signature():
    doc = demo.simulate("gemini")
    doc["second_request"]["contents"][-2]["parts"][0].pop("thoughtSignature")
    with pytest.raises(c.Violation, match="changed_history"):
        c.replay(doc)


@pytest.mark.parametrize(
    "change,code",
    [
        ({"options": {}}, "invalid_arguments"),
        ({"options": {"delivery": "unexpected"}}, "invalid_arguments"),
        ({"order_id": "T-12"}, "wrong_order"),
        ({"surprise": True}, "invalid_arguments"),
    ],
)
def test_bad_arguments_despite_normal_text(change, code):
    doc = demo.simulate("chat")
    message = doc["first"]["choices"][0]["message"]
    message["content"] = "synthetic"
    message["tool_calls"][0]["function"]["arguments"] = json.dumps({**c.ORDER, **change})
    with pytest.raises(c.Violation, match=code):
        c.replay(doc)


def test_json_status_and_chat_partial_arguments():
    doc = demo.simulate("chat")
    doc["first"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{"
    with pytest.raises(c.Violation, match="invalid_arguments"):
        c.replay(doc)
    doc = demo.simulate("responses")
    doc["final"]["status"] = "incomplete"
    with pytest.raises(c.Violation, match="bad_finish"):
        c.replay(doc)


def test_error_and_wrong_tool():
    reply = demo.first("messages")
    reply["content"][0]["name"] = "other"
    with pytest.raises(c.Violation, match="wrong_tool"):
        c.followup("messages", {}, reply, "marker")
    with pytest.raises(c.Violation, match="upstream_error"):
        c.finish("messages", {"error": {"details": "private"}}, "marker")


def test_verify_redacts_data(tmp_path, capsys):
    path = tmp_path / "input.json"
    doc = demo.simulate("gemini")
    path.write_text(json.dumps(doc))
    assert main(["verify", str(path), "--json"]) == 0
    assert doc["receipt"] not in capsys.readouterr().out
    doc["final"]["candidates"][0]["content"]["parts"][0]["text"] = "private"
    path.write_text(json.dumps(doc))
    assert main(["verify", str(path)]) == 1
    assert "private" not in capsys.readouterr().err
    path.write_text("invalid data")
    assert main(["verify", str(path)]) == 2


def test_demo_offline_report(tmp_path):
    path = tmp_path / "out.md"
    assert main(["demo", "--out", str(path)]) == 0
    text = path.read_text(encoding="utf-8")
    assert text.count("PASS") == 6 and "lookup_order" not in text
    assert main(["demo", "--out", str(path)]) == 2
    assert main(["report"]) == 2


def test_local_detector_interface():
    def analyze(batch, strict):
        assert strict is True and len(batch) == 3
        return {
            "decision": "scored",
            "used_outputs": 3,
            "results": [{"model": "test-model"}],
            "probability": 0.94,
            "probability_scope": "reference-closed-set",
        }

    row = dubias.analyze(SimpleNamespace(analyze=analyze), [{}, {}, {}], tag="test", model="test-model")
    assert row["rank"] == 1 and row["confidence"] == 0.94
