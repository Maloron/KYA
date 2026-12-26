"""Unit tests for Stage 1 Layer 2 per-task Quality grading."""

import pytest

from kya import core, demo, quality
from kya.quality_tasks import TASKS

BY_ID = {t.id: t for t in TASKS}


@pytest.mark.parametrize(
    "task_id,text",
    [
        ("beads", "255"),
        ("beads", "  255.\n"),
        ("beads", "**255**"),
        ("beads", "`255`"),
        ("wood", "29"),
        ("wood", "```\n29\n```"),
        ("cards", "LJKM"),
        ("cards", " **LJKM**. "),
        ("stack", "ECA"),
        ("stack", "`ECA`."),
        ("initials", "еди"),
        ("initials", "**еди**."),
        ("pier", "07"),
        ("pier", "`07`"),
        ("arrival", "01:35"),
        ("arrival", "**01:35**."),
        ("summary", '{"min":-6,"negative":3}'),
        ("summary", '  {"min":-6,"negative":3}\n'),
    ],
)
def test_grade_ok_exact_and_normalized(task_id, text):
    res = BY_ID[task_id].grade(text)
    assert res["ok"] is True
    assert res["format_warning"] is False
    assert res["match"] in ("exact", "normalized")


@pytest.mark.parametrize(
    "task_id,text",
    [
        ("beads", "Сначала 13 * 21 = 273.\nИтого: 255 бусин."),
        ("wood", "17 + 8 + 4 = 29"),
        ("cards", "L J K M"),
        ("cards", "L, J, K, M"),
        ("cards", "ljkm"),
        ("cards", "Order from left to right:\nFinal answer: LJKM."),
        ("stack", "E, C, A"),
        ("stack", "Remaining letters from top to bottom: ECA"),
        ("initials", "ЕДИ"),
        ("initials", "е, д, и"),
        ("initials", "Обратный порядок первых букв:\nОтвет: еди."),
        ("pier", "7"),
        ("pier", "Самая поздняя запись катера Луч — причал 07"),
        ("pier", "Причал № 7"),
        ("arrival", "1:35"),
        ("arrival", "Местное время прибытия: 01:35"),
        ("arrival", "Время прибытия 1:35"),
        ("summary", '{"min": -6, "negative": 3}'),
        ("summary", '```json\n{"min": -6, "negative": 3}\n```'),
        ("summary", '{"negative":3,"min":-6}'),
        ("summary", 'Here is the result:\n{"min": -6, "negative": 3}'),
    ],
)
def test_grade_format_warning_meaning_correct(task_id, text):
    res = BY_ID[task_id].grade(text)
    assert res["ok"] is True
    assert res["format_warning"] is True
    assert res["match"] == "format_warning"


@pytest.mark.parametrize(
    "task_id,text",
    [
        ("beads", "237"),
        ("beads", "Сначала получили 255, но итог 237"),
        ("beads", "Ответ не 255"),
        ("beads", "Ответ: 237 или 255"),
        ("beads", "1255"),
        ("beads", "255.5"),
        ("wood", "36"),
        ("wood", "Not 29"),
        ("wood", "Either 17 or 29"),
        ("cards", "LKJM"),
        ("cards", "Possible orders: JLKM, LJKM"),
        ("cards", "Not LJKM"),
        ("stack", "ACE"),
        ("stack", "Top to bottom: ACE, not ECA"),
        ("initials", "иде"),
        ("initials", "Ответ не еди, а иде"),
        ("pier", "14"),
        ("pier", "12"),
        ("pier", "15:07"),
        ("pier", "Причал 12 или 07"),
        ("arrival", "02:35"),
        ("arrival", "1:35 PM"),
        ("arrival", "Не 01:35"),
        ("arrival", "02:35 или 01:35"),
        ("summary", '{"min":-6,"negative":2}'),
        ("summary", '{"min":"-6","negative":3}'),
        ("summary", '{"min":-6,"negative":true}'),
        ("summary", '{"min":-6,"negative":2,"negative":3}'),
        ("summary", '{"min":-6,"negative":3,"extra":1}'),
        ("summary", 'Не этот JSON:\n```json\n{"min":-6,"negative":3}\n```'),
        ("summary", 'Not this object:\n```json\n{"min": -6, "negative": 3}\n```'),
        ("summary", "not json"),
    ],
)
def test_grade_wrong_answers_still_fail(task_id, text):
    res = BY_ID[task_id].grade(text)
    assert res["ok"] is False
    assert res["format_warning"] is False
    assert res["match"] == "wrong"


def test_quality_scenario_grades_verbose_opus_style_answers_without_breaking_calibration():
    verbose = {
        "beads": "13 * (24 - 3) - 18 = 255",
        "cards": "Final order: LJKM",
        "pier": "Причал 07",
        "summary": '```json\n{"min": -6, "negative": 3}\n```',
        "initials": "Ответ: еди",
        "wood": "Sum is 29",
        "arrival": "Время прибытия: 01:35",
        "stack": "Top to bottom: ECA",
    }
    marks, warnings = {}, {}
    case = quality.scenario("quality.json", marks, format_warnings=warnings)
    target = core.Target("candidate", "messages", "claude-opus-4-6")

    def transport(req):
        task = TASKS[req.turn - 1]
        payload = demo._text("messages", verbose[task.id], False)
        import json

        return core.Reply(200, "application/json", json.dumps(payload))

    res = core.run_suite([target], {"candidate": transport}, max_calls=8, scenarios=[case])
    assert res["rows"][0]["status"] == "PASS"
    scored = quality.score(marks, format_warnings=warnings)
    assert scored["correct"] == 8 and scored["accuracy_pct"] == 100.0
    assert set(scored["format_warnings"]) == set(verbose)
