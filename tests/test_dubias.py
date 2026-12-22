import pytest

from kya.dubias import summarize


def sample(**changes):
    return {
        "tag": "A",
        "model": "version-5",
        "decision": "scored",
        "used": 3,
        "rank": 1,
        "top3": [{"model": "version-5", "score": 2.4}],
        "confidence": 0.65,
        "confidenceScope": "reference-closed-set",
        **changes,
    }


def test_controls_are_opt_in_and_disagreement_preserves_raw_agreement():
    doc = {
        "scores": [
            sample(),
            sample(tag="C", rank=4, top3=[{"model": "version-5.1"}]),
            sample(model="opus", top3=[{"model": "opus"}]),
            {"tag": "B", "model": "opus", "decision": "invalid_call", "http": 403},
        ]
    }
    assert summarize(doc)["ambiguous"] == 0
    result = summarize(doc, controls=("A", "C"))
    assert (result["series"], result["scored"], result["top1"], result["invalid"]) == (4, 3, 2, 1)
    assert result["ambiguous"] == 2
    assert [r["discordant_controls"] for r in result["rows"]] == [True, True, False, False]
    assert result["rows"][3]["http"] == 403
    assert result["rows"][3]["rank"] is None


def test_only_safe_summary_fields_survive_and_partial_is_skipped():
    result = summarize(
        {
            "scores": [
                sample(text="discard", id="discard"),
                sample(tag="B", decision="partial", used=2),
            ],
            "calls": [{"raw": "discard"}],
        }
    )
    assert "discard" not in repr(result)
    assert result["scored"] == result["top1"] == result["invalid"] == 1
    assert result["rows"][1]["top"] is None
    assert result["rows"][1]["confidence"] is None


@pytest.mark.parametrize(
    "scores",
    [
        None,
        [],
        ["oops"],
        [sample(), sample()],
        [sample(used=2)],
        [sample(rank=2)],
        [sample(tag="bad tag")],
        [sample(model="bad\nname")],
        [sample(top3=[None])],
        [sample(confidence=float("nan"))],
        [sample(confidenceScope="unknown")],
        [sample(decision="unknown")],
        [sample(http=True)],
    ],
)
def test_rejects_malformed_input(scores):
    with pytest.raises(ValueError):
        summarize({"scores": scores})
