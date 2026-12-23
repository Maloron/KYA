"""Exercise the process boundary with a synthetic local SDK, never a provider."""

import json
import sys

import pytest

from kya.fingerprint import Detector, DetectorError


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("KYA_PRIVATE_MARKER", "fixture")
    sdk = tmp_path / "sdk/python/src/lmfpd"
    sdk.mkdir(parents=True)
    (sdk / "templates.json").write_text("{}", encoding="utf-8")
    (sdk / "__init__.py").write_text(
        """
import os, sys
from pathlib import Path

assert sys.flags.isolated and sys.dont_write_bytecode
assert "KYA_PRIVATE_MARKER" not in os.environ
try:
    sys.audit("socket.connect", None, None)
except PermissionError:
    pass
else:
    raise RuntimeError("offline guard missing")

def generate_challenges(count):
    assert count == 3
    return [{"prompt": str(n), "expected_count": n} for n in (327, 292, 306)]

class Local:
    def analyze(self, outputs, *, strict):
        assert strict
        assert [r["expected_count"] for r in outputs] == [327, 292, 306]
        print("private diagnostics")
        print("private warning", file=sys.stderr)
        if outputs[0]["text"] == "error":
            raise ValueError("private exception")
        used = sum(bool(r["text"]) for r in outputs)
        ranking = ["claude-opus-5.5", "other"]
        if outputs[0]["text"] == "bad":
            ranking[1] = "unknown"
        return {"decision": "scored" if used == 3 else "unscorable",
                "used_outputs": used, "results": [{"model": m} for m in ranking],
                "probability": 0.8, "probability_scope": "reference-closed-set"}

def load(*, source):
    assert Path(source) == Path.cwd() / "data"
    obj = Local()
    obj.built_at = (Path(source) / "shared_detector.bin").read_text(encoding="utf-8")
    return obj
""",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    (data / "unified_bank.json").write_text(
        json.dumps({"models": [{"id": "claude-opus-5.5"}, {"id": "other"}]}), encoding="utf-8"
    )
    (data / "shared_detector.bin").write_text("2025-01-01T00:00:00Z", encoding="utf-8")
    return tmp_path


def test_isolated_detector_uses_three_prompts_and_returns_only_safe_fields(local, capsys):
    before = sys.modules.get("lmfpd")
    d = Detector(local)
    assert d.built_at == "2025-01-01T00:00:00Z"
    assert d.challenges() == ["327", "292", "306"]
    for spelling in ("claude-opus-5-5", "claude-opus-5.5"):
        assert d.supports(spelling)
        result = d.analyze(["private reply", "2", "3"], tag="one", model=spelling)
        assert result == {
            "tag": "one",
            "model": "claude-opus-5.5",
            "decision": "scored",
            "top": "claude-opus-5.5",
            "rank": 1,
            "confidence": 0.8,
            "used": 3,
            "http": None,
        }
    assert d.analyze(["1", "2", "3"], tag="two", model="other")["rank"] == 2
    partial = d.analyze(["1", "", "3"], tag="two", model="other")
    assert partial["decision"] == "unscorable" and partial["used"] == 2
    assert partial["rank"] is partial["top"] is partial["confidence"] is None
    assert "private" not in "".join(capsys.readouterr())
    assert sys.modules.get("lmfpd") is before
    assert not list(local.rglob("*.pyc"))


def test_no_fuzzy_identity_or_incomplete_round(local):
    d = Detector(local)
    for model in ("claude-opus-5", "claude-opus-5-5-dev", "provider/claude-opus-5.5", "OTHER", None):
        assert not d.supports(model)
        with pytest.raises(DetectorError):
            d.bank_model(model)
    with pytest.raises(DetectorError):
        d.analyze(["1", "2", "3"], tag="one", model="other")
    d.challenges()
    for bad in (["1", "2"], ["a", "b", None], "abc", ["x" * 262145, "2", "3"]):
        with pytest.raises(DetectorError):
            d.analyze(bad, tag="one", model="other")


def test_errors_are_sanitized_and_changed_bank_is_refused(local, capsys):
    d = Detector(local)
    d.challenges()
    for text in ("bad", "error"):
        with pytest.raises(DetectorError) as err:
            d.analyze([text, "private reply", "3"], tag="one", model="other")
        assert "private" not in str(err.value)
    (local / "data/shared_detector.bin").write_text("2025-01-02T00:00:00Z", encoding="utf-8")
    with pytest.raises(DetectorError):
        d.analyze(["1", "2", "3"], tag="one", model="other")
    assert "private" not in "".join(capsys.readouterr())


def test_changed_bank_with_same_date_is_rejected(local):
    d = Detector(local)
    d.challenges()
    with (local / "data/unified_bank.json").open("a", encoding="utf-8") as file:
        file.write(" ")
    assert Detector(local).bank_sha256 != d.bank_sha256
    with pytest.raises(DetectorError):
        d.analyze(["1", "2", "3"], tag="one", model="other")


def test_no_implicit_install_or_download(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected worker")

    monkeypatch.setattr("subprocess.run", forbidden)
    for source in (tmp_path, "", "https://example.org/", "//server/share"):
        with pytest.raises(DetectorError):
            Detector(source)
