"""Check every generated request after serialization, without opening a socket."""

import json

import pytest

from kya import Target, demo, live, profile, run_suite
from kya.usage import LIMIT_FIELDS


@pytest.mark.parametrize("api", live.DEFAULTS)
def test_complete_wire_contract(api):
    endpoint = live.Endpoint("example.org", None, "/v1", "UNUSED", "demo", True)
    caps = {"usage": 128, "limit": 16, "reject_limit": -1, "reasoning": 2048, "reasoning_off": 128}

    def round_trip(req):
        path, raw = live._wire(req, endpoint, 512)
        body = json.loads(raw)
        expected = json.loads(json.dumps(req.body))
        if api == "gemini":
            assert "stream" not in body and "model" not in body
            assert path.endswith(":streamGenerateContent?alt=sse" if req.stream else ":generateContent")
            config = expected.setdefault("generationConfig", {})
        else:
            assert body["model"] == "demo"
            assert body.get("stream", False) is req.stream
            config = expected
        config[LIMIT_FIELDS[api]] = caps.get(req.scenario.partition(".")[0], 512)
        assert body == expected
        # The attachment fixture verifies the original body byte-for-byte, before transport limits.
        return demo.transport(req)

    target = Target("sample", api, "demo")
    report = run_suite([target], {"sample": round_trip}, max_calls=39, scenarios=profile("extended"))
    assert report["calls"] == 39
    assert len(report["rows"]) == 27
    assert all(r["status"] == "PASS" for r in report["rows"])
