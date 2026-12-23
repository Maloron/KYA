"""Calibrate a pairwise judge from blinded labels only. Never read or generate answers."""

from collections import Counter

from .baseline import valid_tag

FORMAT = "kya.judge/1"
_OUTCOMES = ("win", "loss", "tie")
_ORDERS = ("AB", "BA")


def _check(condition):
    if not condition:
        raise ValueError("Проверьте формат оценок, уникальность меток и оба порядка ответов.")


def _pick(candidate, order, pick):
    _check(order in _ORDERS and pick in ("first", "second", "tie", None))
    if pick in ("tie", None):
        return pick
    return "win" if order[0 if pick == "first" else 1] == candidate else "loss"


def _pair(picks):
    if None in picks:
        return "missing"
    return picks[0] if picks[0] == picks[1] else "split"


def _rate(count, total):
    return {"count": count, "total": total, "pct": 100 * count / total if total else None}


def summarize(doc):
    """Keep disagreements and missing pairs visible. Never average away an order flip."""
    _check(isinstance(doc, dict) and doc.keys() == {"format", "cases"} and doc["format"] == FORMAT)
    _check(isinstance(doc["cases"], list) and doc["cases"])
    seen = set()
    people, judge, flips = Counter(), Counter(), Counter()
    human_missing = judge_missing = human_ties = judge_ties = 0
    matrix = {key: dict.fromkeys((*_OUTCOMES, "split"), 0) for key in _OUTCOMES}
    for case in doc["cases"]:
        _check(isinstance(case, dict) and case.keys() == {"id", "candidate", "humans", "judge"})
        _check(valid_tag(case["id"]) and case["id"] not in seen)
        seen.add(case["id"])
        candidate, ratings, votes = case["candidate"], case["humans"], case["judge"]
        _check(candidate in ("A", "B") and isinstance(ratings, list) and len(ratings) == 2)
        _check(isinstance(votes, dict) and votes.keys() == set(_ORDERS))
        humans = []
        for rating in ratings:
            _check(isinstance(rating, dict) and rating.keys() == {"id", "order", "pick"})
            _check(valid_tag(rating["id"]))
            humans.append(_pick(candidate, rating["order"], rating["pick"]))
        _check(ratings[0]["id"] != ratings[1]["id"])
        ordered = [_pick(candidate, order, votes[order]) for order in _ORDERS]
        human_missing += humans.count(None)
        judge_missing += ordered.count(None)
        human_ties += humans.count("tie")
        judge_ties += ordered.count("tie")
        consensus, decision = _pair(humans), _pair(ordered)
        people[consensus] += 1
        judge[decision] += 1
        if decision == "split":
            # With AB and BA, opposite winners imply the same position was picked twice.
            flips["tie" if "tie" in ordered else votes["AB"]] += 1
        if consensus in matrix and decision != "missing":
            matrix[consensus][decision] += 1

    n = len(seen)
    human_pairs = n - people["missing"]
    agreed = human_pairs - people["split"]
    judge_pairs = n - judge["missing"]
    decisive = judge_pairs - judge["tie"] - flips["tie"]
    stable = judge["win"] + judge["loss"]
    wins, losses, ties = (sum(matrix[k].values()) for k in _OUTCOMES)
    matched = matrix["win"]["win"] + matrix["loss"]["loss"]
    compared = wins + losses + ties
    rates = {
        "human_missing_votes": _rate(human_missing, 2 * n),
        "human_tie_votes": _rate(human_ties, 2 * n - human_missing),
        "human_missing_pairs": _rate(people["missing"], n),
        "human_agreement": _rate(agreed, human_pairs),
        "human_disagreement": _rate(people["split"], human_pairs),
        "human_ties": _rate(people["tie"], human_pairs),
        "judge_missing_votes": _rate(judge_missing, 2 * n),
        "judge_tie_votes": _rate(judge_ties, 2 * n - judge_missing),
        "judge_missing_pairs": _rate(judge["missing"], n),
        "judge_ties": _rate(judge["tie"], judge_pairs),
        "unstable": _rate(judge["split"], judge_pairs),
        "tie_flip": _rate(flips["tie"], judge_pairs),
        "first_twice": _rate(flips["first"], decisive),
        "second_twice": _rate(flips["second"], decisive),
        "first_picks": _rate(stable + 2 * flips["first"], 2 * decisive),
        "second_picks": _rate(stable + 2 * flips["second"], 2 * decisive),
        "coverage": _rate(compared, n),
        "consensus_coverage": _rate(compared, agreed),
        **{f"coverage_{k}": _rate(sum(matrix[k].values()), people[k]) for k in _OUTCOMES},
        "agreement": _rate(matched + matrix["tie"]["tie"], compared),
        "decisive_agreement": _rate(matched, wins + losses),
        "false_wins": _rate(matrix["loss"]["win"], losses),
        "false_losses": _rate(matrix["win"]["loss"], wins),
        "ties_overruled": _rate(matrix["tie"]["win"] + matrix["tie"]["loss"], ties),
    }
    return {"format": "kya.judge-result/1", "cases": n, "rates": rates, "matrix": matrix}


def describe(result):
    rates = result["rates"]

    def show(key):
        row = rates[key]
        pct = "нет данных" if row["pct"] is None else f"{row['pct']:.1f}%".replace(".", ",")
        return f"{row['count']}/{row['total']} ({pct})"

    lines = [
        f"## Сверка судьи с двумя людьми · случаев {result['cases']}",
        "",
        f"Судья повторил общий выбор людей в обоих порядках · **{show('agreement')}**.",
        (
            f"Для сверки подошло {show('coverage')} всех случаев. "
            f"Среди случаев согласия людей охват составил {show('consensus_coverage')}."
        ),
        f"Совпадение при выборе людьми победителя · {show('decisive_agreement')}.",
        (
            f"Охват по решению людей · победа кандидата {show('coverage_win')}, "
            f"поражение {show('coverage_loss')}, ничья {show('coverage_tie')}."
        ),
        "",
        "| Выбор людей | Судья за кандидата | За другой ответ | Ничья | Выбор меняется |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, title in zip(_OUTCOMES, ("За кандидата", "За другой ответ", "Ничья")):
        row = result["matrix"][key]
        lines.append(f"| {title} | {row['win']} | {row['loss']} | {row['tie']} | {row['split']} |")
    lines += [
        "",
        f"- Ошибочные победы кандидата · {show('false_wins')}. Ошибочные поражения · {show('false_losses')}.",
        f"- Судья выбрал одного победителя при ничьей у людей · {show('ties_overruled')}.",
        "",
        "### Порядок ответов",
        "",
        (
            f"Решение изменилось при перестановке · {show('unstable')}. "
            f"Ничья лишь в одном порядке · {show('tie_flip')}."
        ),
        "",
        "Для подсчёта позиций учитываем пары с выбором победителя в обоих порядках.",
        "",
        f"- Дважды выбрана первая позиция · {show('first_twice')}. Дважды вторая · {show('second_twice')}.",
        f"- Все выборы первой позиции · {show('first_picks')}. Второй · {show('second_picks')}.",
        "",
        "### Полнота оценок",
        "",
        f"Люди согласны · {show('human_agreement')}. Разошлись · {show('human_disagreement')}.",
        "",
        "| Оценки | Пропущено голосов | За ничью среди поданных | Неполные пары | Две ничьи среди полных пар |",
        "|---|---:|---:|---:|---:|",
    ]
    for prefix, title in (("human", "Люди"), ("judge", "Судья")):
        cells = [
            show(f"{prefix}_{name}") for name in ("missing_votes", "tie_votes", "missing_pairs", "ties")
        ]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
