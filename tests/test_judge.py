"""Offline calibration from categorical labels. No answers, API client or credentials."""

import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

from kya import judge
from kya.__main__ import load, main

EXAMPLE = Path(__file__).parents[1] / "judge.example.json"
POSITIONS = {
    "AB": {"A": "first", "B": "second", "tie": "tie", None: None},
    "BA": {"A": "second", "B": "first", "tie": "tie", None: None},
}


def case(candidate="A", humans=("A", "A"), votes=("A", "A"), orders=("AB", "BA")):
    return {
        "id": "blind-case",
        "candidate": candidate,
        "humans": [
            {"id": f"human-{i}", "order": order, "pick": POSITIONS[order][humans[i]]}
            for i, order in enumerate(orders)
        ],
        "judge": {"AB": POSITIONS["AB"][votes[0]], "BA": POSITIONS["BA"][votes[1]]},
    }


def evaluate(row):
    return judge.summarize({"format": judge.FORMAT, "cases": [row]})


def check_rate(rates, name, count, total):
    assert rates[name] == {
        "count": int(count),
        "total": int(total),
        "pct": 100 * count / total if total else None,
    }


def test_all_2048_choices_orders_ties_and_missing_votes():
    # Generate absolute winners first, independently encode each ranking by display position.
    pairs = list(product(("A", "B", "tie", None), repeat=2))
    for candidate, humans, votes, orders in product("AB", pairs, pairs, product(POSITIONS, repeat=2)):
        row = case(candidate, humans, votes, orders)
        result = evaluate(row)
        rates = result["rates"]
        compared = humans[0] == humans[1] and None not in humans + votes
        decisive = not {"tie", None}.intersection(votes)
        eligible = compared and humans[0] != "tie"
        check_rate(
            rates, "human_agreement", None not in humans and humans[0] == humans[1], None not in humans
        )
        check_rate(rates, "human_missing_votes", humans.count(None), 2)
        check_rate(rates, "judge_tie_votes", votes.count("tie"), 2 - votes.count(None))
        check_rate(rates, "coverage", compared, 1)
        other = "A" if candidate == "B" else "B"
        for key, winner in (("win", candidate), ("loss", other), ("tie", "tie")):
            consensus = humans == (winner, winner)
            check_rate(rates, "coverage_" + key, consensus and compared, consensus)
        check_rate(rates, "agreement", compared and humans == votes, compared)
        check_rate(rates, "decisive_agreement", eligible and humans == votes, eligible)
        check_rate(rates, "unstable", None not in votes and votes[0] != votes[1], None not in votes)
        check_rate(rates, "tie_flip", None not in votes and votes.count("tie") == 1, None not in votes)
        check_rate(rates, "first_twice", votes == ("A", "B"), decisive)
        check_rate(rates, "second_twice", votes == ("B", "A"), decisive)
        first = (votes[0] == "A") + (votes[1] == "B")
        check_rate(rates, "first_picks", first if decisive else 0, 2 * decisive)
        check_rate(rates, "second_picks", 2 - first if decisive else 0, 2 * decisive)
        win, loss = eligible and humans[0] == candidate, eligible and humans[0] != candidate
        check_rate(rates, "false_wins", loss and votes == (candidate, candidate), loss)
        check_rate(rates, "false_losses", win and decisive and candidate not in votes, win)
        assert sum(sum(row.values()) for row in result["matrix"].values()) == int(compared)
        assert all(type(v[k]) is int for v in rates.values() for k in ("count", "total"))


def test_fixture_uses_consensus_and_discloses_coverage():
    doc = load(EXAMPLE)
    original = deepcopy(doc)
    result = judge.summarize(doc)
    assert original == doc
    assert result["cases"] == 10
    assert result["matrix"] == {
        "win": {"win": 1, "loss": 1, "tie": 0, "split": 1},
        "loss": {"win": 1, "loss": 0, "tie": 0, "split": 1},
        "tie": {"win": 1, "loss": 0, "tie": 1, "split": 0},
    }
    rates = result["rates"]
    check_rate(rates, "human_agreement", 8, 9)
    check_rate(rates, "human_disagreement", 1, 9)
    check_rate(rates, "human_tie_votes", 4, 19)
    check_rate(rates, "judge_tie_votes", 3, 19)
    check_rate(rates, "coverage", 7, 10)
    check_rate(rates, "consensus_coverage", 7, 8)
    check_rate(rates, "agreement", 2, 7)
    check_rate(rates, "unstable", 4, 9)
    check_rate(rates, "first_picks", 8, 14)
    check_rate(rates, "false_wins", 1, 2)
    check_rate(rates, "false_losses", 1, 3)
    check_rate(rates, "ties_overruled", 1, 2)
    doc["cases"].reverse()
    for item in doc["cases"]:
        item["humans"].reverse()
        item["judge"] = dict(reversed(item["judge"].items()))
    assert judge.summarize(doc) == result


def test_all_absent_and_all_ties_are_different():
    missing = evaluate(case(humans=(None, None), votes=(None, None)))
    ties = evaluate(case(humans=("tie", "tie"), votes=("tie", "tie")))
    for key in ("human_agreement", "agreement", "judge_ties"):
        check_rate(missing["rates"], key, 0, 0)
        check_rate(ties["rates"], key, 1, 1)
    for result in (missing, ties):
        assert "нет данных" in judge.describe(result)
        assert result["rates"]["first_picks"]["pct"] is None
        assert result["rates"]["false_wins"]["pct"] is None
        assert "blind-case" not in str(result) and "human-0" not in judge.describe(result)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {},
        {"format": judge.FORMAT, "cases": []},
        {"format": "other", "cases": [case()]},
        {"format": judge.FORMAT, "cases": [case(), case(candidate="B")]},
        {"format": judge.FORMAT, "cases": [case()], "notes": "private"},
    ],
)
def test_invalid_document(invalid):
    with pytest.raises(ValueError) as error:
        judge.summarize(invalid)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r.update(id="https://private"),
        lambda r: r.update(id="sk-private"),
        lambda r: r.update(candidate="first"),
        lambda r: r.update(answer="private"),
        lambda r: r.update(judge=["first", "second"]),
        lambda r: r["judge"].pop("BA"),
        lambda r: r["judge"].update(AB=False),
        lambda r: r["judge"].update(BA="B"),
        lambda r: r["judge"].update(note="private"),
        lambda r: r["humans"].pop(),
        lambda r: r["humans"].append(r["humans"][0]),
        lambda r: r["humans"][0].update(id="human-1"),
        lambda r: r["humans"][0].update(id={}),
        lambda r: r["humans"][0].update(order="AA"),
        lambda r: r["humans"][1].update(pick="private"),
        lambda r: r["humans"][1].update(pick=0),
        lambda r: r["humans"][1].update(prompt="private"),
        lambda r: r["humans"][1].pop("pick"),
    ],
)
def test_reject_ambiguous_pairs_and_arbitrary_fields(edit):
    row = case()
    edit(row)
    with pytest.raises(ValueError) as error:
        evaluate(row)
    assert "private" not in str(error.value)


def test_cli_preserves_outputs_and_rejects_duplicate_json_fields(tmp_path, capsys):
    cmd = ["judge", "--ratings", str(EXAMPLE)]
    assert main(cmd) == 0
    text = capsys.readouterr().out
    assert "2/7 (28,6%)" in text and "8/14" in text and "c01" not in text
    path = tmp_path / "output.json"
    assert main([*cmd, "--json", "--out", str(path)]) == 0
    assert main([*cmd, "--out", str(path)]) == 2
    assert load(path) == judge.summarize(load(EXAMPLE))
    raw = json.dumps({"format": judge.FORMAT, "cases": [case()]})
    path.write_text(raw.replace('"AB":', '"AB": "private", "AB":'), encoding="utf-8")
    assert main(["judge", "--ratings", str(path)]) == 2
    assert "private" not in capsys.readouterr().err
