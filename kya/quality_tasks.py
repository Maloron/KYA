"""Synthetic, single-turn checks. Bump VERSION when tasks, order or scoring change."""

from dataclasses import dataclass

VERSION = "1"


@dataclass(frozen=True)
class QualityTask:
    id: str
    category: str
    prompt: str
    answer: str

    def accepts(self, text: str) -> bool:
        """Match the entire response, including case and whitespace."""
        return isinstance(text, str) and text == self.answer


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
