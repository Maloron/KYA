"""Exercise quality through the real scheduler on synthetic transports only."""

import json
import sqlite3
from contextlib import closing
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import pytest

from kya import contract, core, demo, live, monitor, quality
from kya.__main__ import main

EXAMPLE = Path(__file__).resolve().parents[1] / "quality.example.json"


def test_quality_alert_sensitivity_on_all_two_round_patterns():
    """Conditional on a fixed perfect baseline, enumerate all 2^16 answer masks."""
    ids = [task.id for task in quality.TASKS]
    reference = {"ready": True, "stable": ids}
    cases = {}
    for correct in product([True, False], repeat=8):
        marks = dict(zip(ids, correct, strict=True))
        cases[correct] = quality._compare(reference, quality.score(marks))

    noise = degraded = rotating = repeated = 0
    for a, b in product(cases, repeat=2):
        state, reason = quality._transition("clear", cases[a], cases[b])
        fired = state == "quality_drop"
        assert reason == ("repeated_tasks" if fired else None)
        # Noise: 90% correct independently. Degraded: first two tasks only 10% correct.
        if fired:
            noise += 9 ** (sum(a) + sum(b))
            degraded += 9 ** (4 - sum(a[:2]) - sum(b[:2]) + sum(a[2:]) + sum(b[2:]))
        if sum(a) == sum(b) == 6:
            if a == b:
                repeated += fired
            else:
                rotating += fired
    assert repeated == 28 and rotating == 0
    # Probability of at least two repeated misses across eight independent tasks.
    assert noise == 100**8 - 99**8 - 8 * 99**7
    # Repeated error probabilities are 81/100 for two tasks and 1/100 for six.
    missed = 19**2 * 99**6 + 2 * 81 * 19 * 99**6 + 6 * 19**2 * 99**5
    assert degraded == 100**8 - missed


def test_sensitivity_on_all_three_round_pairs():
    ids = [task.id for task in quality.TASKS]
    reference = {"ready": True, "stable": ids}
    pairs = [
        quality._compare(reference, quality.score({k: k not in wrong for k in ids}))
        for wrong in combinations(ids, 2)
    ]
    first_on_third = 0
    for a, b, c in product(pairs, repeat=3):
        state, _ = quality._transition("clear", a, b)
        final, reason = quality._transition(state, b, c, a)
        assert final == "quality_drop"
        assert reason == ("repeated_tasks" if b == c else "sustained_drop")
        if a != b and b != c:
            assert state == "clear"
            first_on_third += 1
    assert first_on_third == 28 * 27 * 27


@pytest.mark.parametrize(
    "error_pct,old_pct,new_pct",
    [(10, 0.53238, 1.09029), (30, 27.02476, 49.35077)],
)
def test_sensitivity_with_independent_noise(error_pct, old_pct, new_pct):
    """Exact weights for all 2^24 masks, grouping by the eight middle answers."""
    ids = [task.id for task in quality.TASKS]
    reference = {"ready": True, "stable": ids}
    cases = []
    for correct in product([True, False], repeat=8):
        weight = (100 - error_pct) ** sum(correct) * error_pct ** (8 - sum(correct))
        marks = dict(zip(ids, correct, strict=True))
        cases.append((quality._compare(reference, quality.score(marks)), weight))
    total = sum(weight for _, weight in cases)
    repeated = extra = 0
    for middle, weight in cases:
        same = different = 0
        for neighbor, w in cases:
            # Use a second copy of this neighbor to classify its relation to the middle.
            _, reason = quality._transition("clear", middle, neighbor, neighbor)
            if reason == "repeated_tasks":
                same += w
            elif reason == "sustained_drop":
                different += w
        # Either neighbor repeats at least two misses, or both drop without such a repeat.
        repeated += weight * (total**2 - (total - same) ** 2)
        extra += weight * different**2
    assert round(100 * repeated / total**3, 5) == old_pct
    assert round(100 * (repeated + extra) / total**3, 5) == new_pct
    if error_pct == 10:
        drop = sum(w for run, w in cases if run["signal"] == "drop") / total
        assert round(100 * drop**2, 2) == 3.49
        assert round(100 * drop**3, 2) == 0.65


def test_drop_is_relative_to_specific_skills_not_overall_accuracy(lab):
    for _ in range(3):
        assert lab.cycle(1, 2)["quality"]["correct"] == 6
    assert not lab.cycle(3, 4)["events"]
    row = lab.cycle(3, 4)
    assert row["quality"]["correct"] == 6 and row["events"][0]["state"] == "quality_drop"


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    clock = SimpleNamespace(now=42 * 86400, wrong=set(), fail=None, calls=0)
    clock.time = lambda: clock.now
    clock.monotonic = clock.time
    db = tmp_path / "measurements.sqlite"
    cfg = tmp_path / "plan.json"
    original = quality.simulated

    def local(request):
        clock.calls += 1
        if request.turn == clock.fail:
            return core.Reply(429, "application/json", "{}")
        if request.turn not in clock.wrong:
            return original(request)
        text = "sensitive-wrong-answer"
        raw = demo._text(request.target.api, text, request.stream)
        if request.stream:
            return core.Reply(200, raw["content_type"], raw["sse"])
        return core.Reply(200, "application/json", json.dumps(raw))

    monkeypatch.setattr(monitor, "time", clock)
    monkeypatch.setattr(live, "_post", lambda *a, **k: pytest.fail("unexpected network"))
    monkeypatch.setattr(quality, "simulated", local)

    def cli(*args, expected=0):
        cfg.write_text(json.dumps(doc), encoding="utf-8")
        argv = list(args) + ["--db", str(db)]
        if args[0] == "monitor":
            argv += ["--config", str(cfg)]
        assert main(argv) == expected
        out, err = capsys.readouterr()
        for marker in (
            "sensitive-wrong-answer",
            "KYA_MONITOR_KEY_SAMPLE",
            "provider.example",
            "Four cards",
        ):
            assert marker not in out + err
            assert not db.exists() or marker.encode() not in db.read_bytes()
        if not expected:
            return json.loads(out)

    def cycle(*wrong, fail=None, steps=1):
        clock.wrong = set(wrong)
        clock.fail = fail
        clock.now += steps * doc["targets"][0]["interval_sec"]
        return cli("monitor", "--simulate")

    return SimpleNamespace(doc=doc, target=doc["targets"][0], db=db, cli=cli, cycle=cycle, clock=clock)


@pytest.mark.parametrize("api", contract.APIS)
@pytest.mark.parametrize("case", sorted(quality.CASES))
def test_example_end_to_end(lab, case, api):
    lab.target.update(case=case, api=api)
    plan = lab.cli("monitor")
    assert plan["planned_calls"] == 96 and plan["planned_reserve_usd"] == "0.960000"
    assert plan["max_calls_per_day"] == 104 and plan["max_reserve_usd"] == "1.040000"
    assert not plan["would_exceed_budget"] and plan["could_exceed_budget"]
    assert plan["targets"][0]["tasks"] == 8 and not lab.db.exists()
    r = lab.cycle()
    assert r["outcome"] == "ok" and r["quality"]["accuracy_pct"] == 100
    assert r["quality"]["graded"] == lab.clock.calls == r["calls"] == 8
    q = lab.cli("history")["targets"][0]["quality"]
    assert q["complete_runs"] == 1 and q["reference"]["samples"] == [1]
    assert q["signals"] == {"learning": 1} and q["correct"] == q["graded"] == 8


@pytest.mark.parametrize("case", sorted(quality.CASES))
def test_invalid_unicode_cannot_be_graded(lab, case, monkeypatch):
    lab.target["case"] = case
    for _ in range(3):
        lab.cycle()

    def broken(request):
        bad = demo._text(request.target.api, "\ud800", request.stream)
        if request.stream:
            return core.Reply(200, bad["content_type"], bad["sse"])
        return core.Reply(200, "application/json", json.dumps(bad))

    monkeypatch.setattr(quality, "simulated", broken)
    for _ in range(2):
        row = lab.cycle()
        assert row["reason"] == "malformed_response" and row["quality"]["graded"] == 0
        assert row["quality"]["state"] != "quality_drop"
    q = lab.cli("history")["targets"][0]["quality"]
    assert q["partial_runs"] == 2 and q["accuracy_pct"] == 100


def test_repeated_regression_recovery_and_fixed_reference(lab):
    for _ in range(3):
        assert lab.cycle()["quality"]["signal"] == "learning"
    r = lab.cycle(1, 2)
    assert r["quality"]["signal"] == "drop" and r["events"] == []
    r = lab.cycle(1, 2, 3)
    assert r["state"] == "healthy" and r["quality"]["correct"] == 5
    assert r["quality"]["state"] == "quality_drop"
    assert [ev["state"] for ev in r["events"]] == ["quality_drop"]
    history = lab.cli("history", "--tail", "2")["targets"][0]
    q = history["quality"]
    assert history["success_pct"] == 100 and q["accuracy_pct"] == 87.5
    assert q["reference"]["samples"] == [1, 2, 3] and q["state"] == "quality_drop"
    assert q["errors_by_task"] == {"beads": 2, "cards": 2, "pier": 1}
    assert len(q["recent"]) == 2 and q["latest"]["correct"] == 5
    first_recovery = lab.cycle()
    assert not first_recovery["events"] and first_recovery["quality"]["state"] == "quality_drop"
    interrupted = lab.cycle(fail=4)
    assert interrupted["outcome"] == "quota"
    assert interrupted["quality"]["missing"] == 5 and interrupted["quality"]["accuracy_pct"] is None
    assert not lab.cycle()["events"]
    assert lab.cycle()["events"][0]["state"] == "clear"
    latest = lab.cli("history")["targets"][0]["quality"]
    assert latest["reference"]["samples"] == [1, 2, 3]
    assert latest["partial_runs"] == 1 and latest["graded"] == 64


def test_missed_slot_and_unrelated_errors_do_not_confirm(lab):
    for _ in range(3):
        lab.cycle()
    lab.cycle(1, 2)
    assert not lab.cycle(1, 2, steps=2)["events"]
    assert not lab.cycle(3, 4)["events"]
    assert not lab.cycle(4)["events"]
    assert not lab.cycle(3, 4)["events"]
    assert lab.cli("history")["targets"][0]["quality"]["latest"]["signal"] == "drop"


@pytest.mark.parametrize("case", sorted(quality.CASES))
def test_sustained_drop_evidence_survives_restart_and_short_history(lab, case):
    lab.target["case"] = case
    for _ in range(3):
        lab.cycle()
    assert not lab.cycle(1, 2)["events"]
    assert not lab.cycle(3, 4)["events"]
    row = lab.cycle(5, 6)
    evidence = {
        "reason": "sustained_drop",
        "samples": [4, 5, 6],
        "missed_stable": [["beads", "cards"], ["pier", "summary"], ["initials", "wood"]],
    }
    assert row["state"] == "healthy" and row["quality"]["confirmation"] == evidence
    assert [ev["state"] for ev in row["events"]] == ["quality_drop"]
    assert not lab.cycle()["events"]
    lab.clock.now += 3601
    q = lab.cli("history", "--hours", "1")["targets"][0]["quality"]
    assert q["latest"] is None and q["confirmation"] == evidence
    assert not lab.cycle(steps=2)["events"]
    assert lab.cycle()["events"][0]["state"] == "clear"
    q = lab.cli("history", "--tail", "4")["targets"][0]["quality"]
    assert q["state"] == "clear" and q["confirmation"] is None
    assert q["recent"][0]["confirmation"] == evidence


def test_repeated_tasks_take_priority_without_duplicate_events(lab):
    for _ in range(3):
        lab.cycle()
    lab.cycle(1, 2)
    lab.cycle(3, 4)
    assert lab.cycle(5, 6)["quality"]["confirmation"]["reason"] == "sustained_drop"
    row = lab.cycle(5, 6, 7)
    evidence = row["quality"]["confirmation"]
    assert not row["events"] and evidence["reason"] == "repeated_tasks"
    assert evidence["samples"] == [6, 7]
    assert lab.cycle(1, 2)["quality"]["confirmation"] == evidence
    assert len(lab.cli("history")["events"]) == 1


@pytest.mark.parametrize("gap", ["missed", "partial", "watch", "clear", "budget"])
def test_sustained_drop_requires_consecutive_full_rounds(lab, gap):
    if gap == "budget":
        lab.clock.now += 11 * 3600
        lab.doc["daily_calls"] = 40
    for _ in range(3):
        lab.cycle()
    lab.cycle(1, 2)
    lab.cycle(3, 4)
    if gap == "partial":
        assert lab.cycle(1, 2, fail=7)["quality"]["signal"] == "incomplete"
    elif gap == "watch":
        lab.cycle(2)
    elif gap == "clear":
        lab.cycle()
    elif gap == "budget":
        assert lab.cycle()["outcome"] == "budget"
    first = lab.cycle(5, 6, steps=2 if gap == "missed" else 1)
    second = lab.cycle(7, 8)
    assert first["quality"]["confirmation"] is second["quality"]["confirmation"] is None
    third = lab.cycle(1, 2)
    assert third["quality"]["confirmation"]["samples"] == [
        first["sample"],
        second["sample"],
        third["sample"],
    ]
    assert [ev["state"] for ev in third["events"]] == ["quality_drop"]


def test_rotating_errors_on_unstable_tasks_do_not_confirm(lab):
    for _ in range(3):
        lab.cycle(1, 2)
    for task in (3, 4, 5):
        row = lab.cycle(1, 2, task)
        assert not row["events"] and row["quality"]["signal"] == "watch"
    for pair in [(3, 4), (5, 6), (7, 8)]:
        row = lab.cycle(*pair)
    assert row["quality"]["confirmation"]["reason"] == "sustained_drop"


@pytest.mark.parametrize("already_open", [True, False])
def test_old_journal_can_supply_prior_rounds_without_rewriting_history(lab, already_open):
    for _ in range(3):
        lab.cycle()
    lab.cycle(1, 2)
    second = (1, 2) if already_open else (3, 4)
    lab.cycle(*second)
    with closing(sqlite3.connect(lab.db)) as db, db:
        for sample, raw in db.execute("SELECT sample,payload FROM quality").fetchall():
            payload = json.loads(raw)
            payload.pop("confirmation")
            db.execute("UPDATE quality SET payload=? WHERE sample=?", (json.dumps(payload), sample))
    before = lab.cli("history")["targets"][0]["quality"]
    assert before["confirmation"] is None and (before["state"] == "quality_drop") == already_open
    row = lab.cycle(5, 6)
    assert len(row["events"]) == (0 if already_open else 1)
    assert row["quality"]["confirmation"]["samples"] == [4, 5, 6]
    q = lab.cli("history", "--tail", "3")["targets"][0]["quality"]
    assert "confirmation" not in q["recent"][0] and "confirmation" not in q["recent"][1]
    assert q["latest"]["confirmation"] == q["confirmation"]


def test_weak_reference_cannot_confirm_or_mask_incomplete_round(lab):
    lab.cycle(fail=1)
    for _ in range(3):
        lab.cycle(1, 2, 3)
    for _ in range(2):
        r = lab.cycle(4, 5, 6)
        assert not r["events"] and r["quality"]["signal"] == "weak_reference"
    q = lab.cli("history")["targets"][0]["quality"]
    assert q["reference"]["samples"] == [4, 5, 6] and not q["reference"]["ready"]
    assert q["graded"] == 40 and q["correct"] == 25 and q["partial_runs"] == 1
    for _ in range(3):
        lab.cycle()
    assert not lab.cycle(1, 2)["events"]
    assert lab.cycle(1, 2)["events"][0]["state"] == "quality_drop"
    q = lab.cli("history")["targets"][0]["quality"]
    assert q["reference"]["samples"] == [7, 8, 9] and q["reference"]["ready"]


def test_budget_blocks_whole_series_and_version_change_needs_new_target(lab, monkeypatch):
    lab.doc.update(daily_calls=8)
    lab.cycle()
    r = lab.cycle()
    assert r["outcome"] == "budget" and "quality" not in r and lab.clock.calls == 8
    monkeypatch.setattr(quality, "VERSION", "changed")
    lab.cli("monitor", "--simulate", expected=2)
    assert lab.clock.calls == 8


def test_incompatible_settings_rejected_before_probe(lab):
    lab.target.update(tariff={"input": "1", "output": "2"})
    lab.cli("monitor", "--simulate", expected=2)
    assert not lab.db.exists() and lab.clock.calls == 0
