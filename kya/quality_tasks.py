"""Synthetic, single-turn checks. Bump VERSION when tasks, order or scoring change."""

import re
from dataclasses import dataclass

from .common import parse_json

VERSION = "1"

_NEGATION_RE = re.compile(
    r"(?:^|[\s(,;:\-—])(не|нет|кроме|вместо|not|no|except|instead|neither|nor|never)(?:[\s.,;:!?)\-—]|$)",
    re.IGNORECASE,
)
_ALT_RE = re.compile(
    r"(?:^|[\s(,;:\-—])(или|либо|or)(?:[\s.,;:!?)\-—]|$)",
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_INT_RE = re.compile(r"(?<![\d.,:])[-+]?\d+(?!(?:[.,]\d|[\d:]))")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}:\d{2})(?!\d)(?:\s*(am|pm))?", re.IGNORECASE)


def _strip_md(text: str, *, trailing_dot: bool = True) -> str:
    s = text.strip()
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    changed = True
    while changed and s:
        changed = False
        if trailing_dot and s.endswith(".") and not s.endswith(".."):
            s = s[:-1].strip()
            changed = True
        for wrap in ("**", "__", "`", "*", "_"):
            if len(s) > 2 * len(wrap) and s.startswith(wrap) and s.endswith(wrap):
                s = s[len(wrap) : -len(wrap)].strip()
                changed = True
    return s


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _clean_line(line: str) -> str:
    s = re.sub(r"[`*_]", "", line).strip()
    return s


def _has_negation(line: str) -> bool:
    return bool(_NEGATION_RE.search(line))


def _grade_integer(text: str, answer: str, *, allow_no_leading_zero: bool = False) -> dict:
    cleaned = _strip_md(text)
    if cleaned == answer:
        return {"ok": True, "match": "normalized", "format_warning": False}
    accepted = {answer, answer.lstrip("0") or "0"} if allow_no_leading_zero else {answer}
    if allow_no_leading_zero and cleaned in accepted:
        return {"ok": True, "match": "format_warning", "format_warning": True}
    line = _clean_line(_last_line(text))
    if line and not _has_negation(line):
        nums = _INT_RE.findall(line)
        if nums and nums[-1] in accepted and not (_ALT_RE.search(line) and any(n not in accepted for n in nums)):
            return {"ok": True, "match": "format_warning", "format_warning": True}
    return {"ok": False, "match": "wrong", "format_warning": False}


def _grade_letters(text: str, answer: str, *, cyrillic: bool = False) -> dict:
    cleaned = _strip_md(text)
    if cleaned == answer:
        return {"ok": True, "match": "normalized", "format_warning": False}
    compact = re.sub(r"[\s,\-–—]+", "", cleaned)
    if compact.lower() == answer.lower() and re.fullmatch(
        r"(?:[А-Яа-яЁё]|[\s,\-–—])+" if cyrillic else r"(?:[A-Za-z]|[\s,\-–—])+",
        cleaned,
    ):
        return {"ok": True, "match": "format_warning", "format_warning": True}
    line = _clean_line(_last_line(text))
    if not line or _has_negation(line):
        return {"ok": False, "match": "wrong", "format_warning": False}
    letters = set(answer.lower())
    n = len(answer)
    if cyrillic:
        word_re = rf"(?<![А-Яа-яЁё])[А-Яа-яЁё]{{{n}}}(?![А-Яа-яЁё])"
        sep_re = r"(?<![А-Яа-яЁё])" + r"[\s,\-–—]+".join("[А-Яа-яЁё]" for _ in range(n)) + r"(?![А-Яа-яЁё])"
    else:
        word_re = rf"(?<![A-Za-z])[A-Za-z]{{{n}}}(?![A-Za-z])"
        sep_re = r"(?<![A-Za-z])" + r"[\s,\-–—]+".join("[A-Za-z]" for _ in range(n)) + r"(?![A-Za-z])"
    candidates = []
    for m in re.finditer(word_re, line):
        token = m.group(0)
        if set(token.lower()) == letters:
            candidates.append(token.lower())
    for m in re.finditer(sep_re, line):
        token = re.sub(r"[\s,\-–—]+", "", m.group(0))
        if set(token.lower()) == letters:
            candidates.append(token.lower())
    if len(candidates) == 1 and candidates[0] == answer.lower():
        return {"ok": True, "match": "format_warning", "format_warning": True}
    return {"ok": False, "match": "wrong", "format_warning": False}


def _grade_arrival(text: str, answer: str) -> dict:
    cleaned = _strip_md(text)
    if cleaned == answer:
        return {"ok": True, "match": "normalized", "format_warning": False}
    no_zero = answer.lstrip("0")
    if cleaned == no_zero:
        return {"ok": True, "match": "format_warning", "format_warning": True}
    line = _clean_line(_last_line(text))
    if line and not _has_negation(line):
        matches = list(_TIME_RE.finditer(line))
        if matches:
            last_time, meridiem = matches[-1].group(1), matches[-1].group(2)
            other_times = [m.group(1) for m in matches if m.group(1) not in (answer, no_zero)]
            if (
                (meridiem is None or meridiem.lower() == "am")
                and last_time in (answer, no_zero)
                and not (_ALT_RE.search(line) and other_times)
            ):
                return {"ok": True, "match": "format_warning", "format_warning": True}
    return {"ok": False, "match": "wrong", "format_warning": False}


def _valid_summary_json(raw: str) -> bool:
    try:
        obj = parse_json(raw)
    except (ValueError, TypeError, RecursionError):
        return False
    return (
        isinstance(obj, dict)
        and set(obj.keys()) == {"min", "negative"}
        and type(obj["min"]) is int
        and type(obj["negative"]) is int
        and obj["min"] == -6
        and obj["negative"] == 3
    )


def _grade_summary(text: str, answer: str) -> dict:
    stripped = text.strip()
    if stripped == answer:
        return {"ok": True, "match": "normalized", "format_warning": False}
    unwrapped = _strip_md(stripped, trailing_dot=False)
    if _valid_summary_json(unwrapped):
        return {"ok": True, "match": "format_warning", "format_warning": True}
    # Check JSON objects embedded in prose or fenced blocks at the end of the response.
    fenced = list(re.finditer(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, flags=re.DOTALL | re.IGNORECASE))
    if fenced and _valid_summary_json(fenced[-1].group(1).strip()):
        prefix = stripped[: fenced[-1].start()]
        if not _has_negation(_last_line(prefix)):
            return {"ok": True, "match": "format_warning", "format_warning": True}
    line = _clean_line(_last_line(stripped))
    if line and not _has_negation(line):
        objs = re.findall(r"\{[^{}]*\}", line)
        if objs and _valid_summary_json(objs[-1]):
            return {"ok": True, "match": "format_warning", "format_warning": True}
    return {"ok": False, "match": "wrong", "format_warning": False}


@dataclass(frozen=True)
class QualityTask:
    id: str
    category: str
    prompt: str
    answer: str

    def accepts(self, text: str) -> bool:
        """Match the entire response, including case and whitespace."""
        return isinstance(text, str) and text == self.answer

    def grade(self, text: str) -> dict:
        """Evaluate meaning and format separately per fixed task."""
        if not isinstance(text, str):
            return {"ok": False, "match": "wrong", "format_warning": False}
        if text == self.answer:
            return {"ok": True, "match": "exact", "format_warning": False}
        if self.id in ("beads", "wood"):
            return _grade_integer(text, self.answer)
        if self.id == "pier":
            return _grade_integer(text, self.answer, allow_no_leading_zero=True)
        if self.id in ("cards", "stack"):
            return _grade_letters(text, self.answer, cyrillic=False)
        if self.id == "initials":
            return _grade_letters(text, self.answer, cyrillic=True)
        if self.id == "arrival":
            return _grade_arrival(text, self.answer)
        if self.id == "summary":
            return _grade_summary(text, self.answer)
        return {"ok": False, "match": "wrong", "format_warning": False}


TASKS = (
    QualityTask(
        "beads",
        "arithmetic",
        "В мастерской было 13 коробок по 24 бусины. Из каждой коробки убрали по 3 треснувшие "
        "бусины. Из оставшихся взяли 18 бусин на браслет. Сколько бусин осталось в коробках? "
        "Ответь только целым числом.",
        "255",
    ),
    QualityTask(
        "cards",
        "logic",
        "Four cards J, K, L and M lie in a row. K is immediately to the left of M. "
        "L is somewhere to the left of K. J is at neither end. "
        "Return only the four uppercase letters from left to right with no spaces.",
        "LJKM",
    ),
    QualityTask(
        "pier",
        "extraction",
        "В журнале за один день записаны время, название катера и номер причала. "
        "Укажи причал катера «Луч» по самой поздней записи о нём. Ответь только двумя цифрами.\n"
        "15:40 Луч 07\n16:05 Лучик 14\n14:50 Луч 12\n16:20 Волна 03",
        "07",
    ),
    QualityTask(
        "summary",
        "format",
        "For the list [5,-6,0,-2,-6,8], report the minimum and the number of negative entries, "
        "counting duplicates. Return only a JSON object with integer values and keys "
        '"min" and "negative" in that order, with no whitespace.',
        '{"min":-6,"negative":3}',
    ),
    QualityTask(
        "initials",
        "instruction",
        "Из списка «липа, ива, сосна, дуб, вяз, ель» возьми слова на чётных позициях, "
        "считая с единицы. Запиши их первые буквы в обратном порядке. "
        "Ответь только строчными буквами без разделителей.",
        "еди",
    ),
    QualityTask(
        "wood",
        "filtering",
        "Sum the numbers on lines that start exactly with oak|. Return only the integer sum.\n"
        "oak|17\nred-oak|91\noak|8\noaks|20\nOak|7\noak|4",
        "29",
    ),
    QualityTask(
        "arrival",
        "time",
        "Поезд вышел в 22:48 по времени города отправления. Поездка длилась 3 часа 47 минут. "
        "В городе прибытия часы отстают на один час от часов города отправления. "
        "Укажи только местное время прибытия в 24-часовом формате ЧЧ:ММ.",
        "01:35",
    ),
    QualityTask(
        "stack",
        "sequence",
        "An empty stack supports PUSH (add one letter to the top) and POP (remove the top letter). "
        "Perform these operations in order. PUSH A, PUSH B, POP, PUSH C, PUSH D, POP, PUSH E. "
        "Return only the remaining uppercase letters from top to bottom with no spaces.",
        "ECA",
    ),
)
