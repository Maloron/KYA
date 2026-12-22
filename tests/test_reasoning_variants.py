import pytest

from kya import Scenario, Target, Violation, demo, profile, reasoning, run_suite

CASES = {case.name: case for case in profile("extended") if case.name.startswith("reasoning")}


def _exchange(api, case):
    seen = []

    def transport(request):
        seen.append(request)
        return demo.transport(request)

    target = Target("local", api, "any-model")
    report = run_suite([target], {"local": transport}, scenarios=[case], max_calls=1)
    assert report["calls"] == len(seen) == 1
    assert report["rows"][0]["status"] == "PASS"
    request = seen[0]
    assert request.scenario == case.name and request.stream is case.stream
    return request


@pytest.mark.parametrize("fmt", ["json", "sse"])
@pytest.mark.parametrize("on", [True, False])
def test_messages_adaptive_without_budget(fmt, on):
    original = CASES[("reasoning." if on else "reasoning_off.") + fmt]
    case = reasoning.for_mode(original, "adaptive")
    assert case is not original and case.calls == original.calls == 1
    assert case.name == original.name and case.stream is original.stream
    body = _exchange("messages", case).body
    assert body["thinking"] == {"type": "adaptive" if on else "disabled"}
    assert body["max_tokens"] == (2048 if on else 128)
    assert body.get("stream", False) is (fmt == "sse")
    if on:
        assert _exchange("messages", original).body["thinking"] == {
            "type": "enabled",
            "budget_tokens": 1024,
        }


@pytest.mark.parametrize("fmt", ["json", "sse"])
def test_gemini_level_without_budget(fmt):
    original = CASES["reasoning." + fmt]
    case = reasoning.for_mode(original, "level")
    body = _exchange("gemini", case).body
    assert case.name == original.name and case.stream is original.stream
    assert "model" not in body and "stream" not in body
    assert body["generationConfig"] == {
        "maxOutputTokens": 2048,
        "thinkingConfig": {"thinkingLevel": "MEDIUM", "includeThoughts": True},
    }
    assert _exchange("gemini", original).body["generationConfig"]["thinkingConfig"] == {
        "thinkingBudget": 1024,
        "includeThoughts": True,
    }


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "api,mode", [("messages", "budget"), ("gemini", "budget"), ("chat", "effort"), ("responses", "effort")]
)
def test_original_controls_are_unchanged(api, mode, name):
    original = CASES[name]
    assert _exchange(api, reasoning.for_mode(original, mode)) == _exchange(api, original)


@pytest.mark.parametrize("fmt", ["json", "sse"])
def test_level_has_no_explicit_off(fmt):
    with pytest.raises(ValueError, match="unsupported reasoning mode"):
        reasoning.for_mode(CASES["reasoning_off." + fmt], "level")


@pytest.mark.parametrize(
    "api,mode", [("gemini", "adaptive"), ("messages", "level"), ("chat", "budget"), ("messages", "effort")]
)
def test_mismatched_api_is_rejected_before_send(api, mode):
    case = reasoning.for_mode(CASES["reasoning.json"], mode)
    with pytest.raises(ValueError, match="unsupported reasoning mode"):
        case.check(api, "any-model", lambda _: pytest.fail("unexpected request"))


def test_only_known_modes_and_builtin_probes_are_bound():
    with pytest.raises(ValueError, match="unsupported reasoning mode"):
        reasoning.for_mode(CASES["reasoning.json"], "unknown")
    custom = Scenario("reasoning.json", 1, lambda *_: None)
    with pytest.raises(ValueError, match="built-in"):
        reasoning.for_mode(custom, "budget")


@pytest.mark.parametrize(
    "api,mode,bad",
    [
        ("messages", "adaptive", {"type": "adaptive", "budget_tokens": 1024}),
        ("gemini", "level", {"thinkingLevel": "MEDIUM", "includeThoughts": True, "thinkingBudget": 1024}),
        ("gemini", "level", {"thinkingLevel": "MEDIUM", "includeThoughts": False}),
        ("gemini", "level", {"thinkingLevel": "LOW", "includeThoughts": True}),
    ],
)
def test_demo_rejects_mixed_or_invalid_controls(api, mode, bad):
    request = _exchange(api, reasoning.for_mode(CASES["reasoning.json"], mode))
    if api == "messages":
        request.body["thinking"] = bad
    else:
        request.body["generationConfig"]["thinkingConfig"] = bad
    with pytest.raises(Violation, match="wrong_probe"):
        reasoning.demo_reply(request)
