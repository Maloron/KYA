import re
from itertools import permutations

import pytest

from kya.quality_tasks import TASKS, VERSION

CASES = {
    "beads": ("255", "291", "294"),
    "cards": ("LJKM", "LKMJ", "JLKM"),
    "pier": ("07", "7", "12", "14", "03"),
    "summary": (
        '{"min":-6,"negative":3}',
        '{"min":-6,"negative":2}',
        '{"negative":3,"min":-6}',
        '{"min":-6, "negative":3}',
        '{"min":-6,"negative":true}',
        '{"min":-6,"negative":2,"negative":3}',
    ),
    "initials": ("еди", "иде", "всл", "ЕДИ"),
    "wood": ("29", "36", "49", "120"),
    "arrival": ("01:35", "1:35", "02:35", "03:35"),
    "stack": ("ECA", "ACE", "EAC"),
}


def test_bank_contract():
    assert VERSION == "1"
    assert isinstance(TASKS, tuple)
    assert tuple(task.id for task in TASKS) == tuple(CASES)
    assert len({task.prompt for task in TASKS}) == len(TASKS)
    for task in TASKS:
        assert task.prompt.strip()
        for field in (task.id, task.category):
            assert re.fullmatch(r"[a-z][a-z0-9-]{0,23}", field)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_accepts_only_the_expected_response(task):
    correct, *wrong = CASES[task.id]
    assert task.answer == correct
    assert task.accepts(correct) is True
    for text in (*wrong, "", None, 255, f" {correct}", f"{correct}\n", f"Answer {correct}", f"{correct}."):
        assert task.accepts(text) is False


def test_cards_have_one_solution():
    solutions = [
        "".join(row)
        for row in permutations("JKLM")
        if row.index("K") + 1 == row.index("M") and row.index("L") < row.index("K") and "J" in row[1:3]
    ]
    assert solutions == [CASES["cards"][0]]
