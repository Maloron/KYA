"""Markdown and semantic differences for validated kya.models/1 documents."""

from .catalog import FEATURES, uses_tools
from .contract import APIS

_API = {
    "messages": "Claude Messages",
    "chat": "OpenAI Chat",
    "responses": "OpenAI Responses",
    "gemini": "Gemini",
}
_LABEL = {
    "text": "Текст",
    "stream": "SSE",
    "tools": "Вызов",
    "choice": "Выбор",
    "forced": "Обяз.",
    "refs": "`$ref`",
    "parallel": "Пара",
    "structured": "Схема",
    "image": "PNG",
    "pdf": "PDF",
    "reasoning": "Вкл.",
    "reasoning_off": "Выкл.",
    "usage": "Счётчики токенов",
    "limits": "Лимиты ответа",
    "mode": "Режим",
    "source": "Источник",
    "as_of": "Дата",
    "chat_policy": "Ограничение Chat",
}
_CHAT = {
    "gateway_only": "Chat только через шлюз",
    "gateway_tools": "функции в Chat только через шлюз",
    "tools_effort_none": "функции с `reasoning_effort=none` на каждом ходе",
}
_MARK = {"check": "+", "exclude": "−", "unknown": "?"}
_KIND = {"added": "Добавлена", "removed": "Удалена", "changed": "Изменена"}
_GUIDE = (
    "Это план проверок по выбранной матрице. Для вывода таблицы KYA не обращается к моделям.",
    "",
    "**+** выбрано для проверки · **−** исключено из плана · **?** нет данных.",
    "",
    "Вызов и выбор относятся к инструментам. Пара означает два параллельных вызова.",
    "Столбец `$ref` обозначает ссылки в схеме инструмента, «Схема» — ответ по JSON Schema.",
    "Для теста инструментов нужны одновременно вызов и выбор. Для потоковой версии дополнительно нужен SSE.",
    "«Обяз.» означает принудительный вызов. Он нужен также для тестов пары и вложенных ссылок.",
    "",
    "Вкл. и выкл. относятся к рассуждениям.",
    "При `none` способ запроса ещё не выбран, обе проверки пропускаются даже при «+».",
    (
        "Режимы · `effort` задаёт усилие, `budget` — бюджет токенов, `adaptive` — адаптивный режим Claude, "
        "`level` и `level_high` — уровни MEDIUM и HIGH у Gemini."
    ),
)


def chat_note(info):
    policy = info.get("chat_policy")
    if not policy:
        return ""
    if policy != "gateway_only" and not any(uses_tools(name) for name in (*info["run"], *info["skip"])):
        return ""
    if policy == "tools_effort_none":
        return _CHAT[policy]
    return _CHAT[policy] + (" · проверяем совместимость" if info.get("gateway_chat") else " · пропуск")


def _index(doc):
    rows = {}
    for model in doc["models"]:
        fields = {k: model[k] for k in ("source", "as_of", "mode")}
        if "chat_policy" in model:
            fields["chat_policy"] = model["chat_policy"]
        fields.update(dict.fromkeys(FEATURES, "unknown"))
        for state in ("check", "exclude"):
            fields.update(dict.fromkeys(model[state], state))
        rows[model["api"], model["id"]] = fields
    return rows


def _line(cells):
    return "| " + " | ".join(cells) + " |"


def markdown(doc) -> str:
    rows = _index(doc)
    out = [
        "# KYA · Матрица возможностей моделей",
        "",
        f"Уникальных ID · {len({name for _, name in rows})}. Пар модели и API · {len(rows)}.",
        "",
        *_GUIDE,
    ]
    common = {}
    for key in ("text", "usage", "limits"):
        states = {fields[key] for fields in rows.values()}
        if len(states) == 1:
            common[key] = states.pop()
    if common:
        summary = " · ".join(f"{_LABEL[k]} **{_MARK[v]}**" for k, v in common.items())
        if any(fields.get("chat_policy") == "gateway_only" for fields in rows.values()):
            out += ["", f"Для доступных подключений с учётом ограничений Chat · {summary}"]
        else:
            out += ["", f"Для всех моделей · {summary}"]

    columns = [k for k in FEATURES if k not in common]
    sources = {}
    for api in APIS:
        models = sorted(model for a, model in rows if a == api)
        if not models:
            continue
        out += ["", f"## {_API[api]}", ""]
        policies = any("chat_policy" in rows[api, name] for name in models)
        if policies:
            out += [
                "Для помеченных строк «+» действует с указанным ограничением.",
                "Пробы совместимости шлюза включаются отдельно через `--gateway-chat`.",
                "",
            ]
        header = [
            "Модель",
            *(["Ограничение Chat"] if policies else []),
            *(_LABEL[k] for k in columns),
            "Режим",
            "Источник",
        ]
        out += [_line(header), _line(["---"] + [":---:"] * (len(header) - 1))]
        for model in models:
            fields = rows[api, model]
            source = sources.setdefault((fields["source"], fields["as_of"]), len(sources) + 1)
            marks = [_MARK[fields[key]] for key in columns]
            if policies:
                marks.insert(0, _CHAT.get(fields.get("chat_policy"), "—"))
            out.append(_line([f"`{model}`", *marks, f"`{fields['mode']}`", str(source)]))
    out += ["", "## Источники", ""]
    for (name, stamp), number in sources.items():
        out.append(f"{number}. `{name}` · {stamp}")
    if any(name == "example" for name, _ in sources):
        out += [
            "",
            (
                "Строки `example` показывают пример настройки. Дата условная. "
                "Доступность модели и её функций проверяйте на выбранном подключении."
            ),
        ]
    return "\n".join(out)


def diff(before, after) -> list[dict]:
    """Compare by exact (API, model). Null means absent, distinct from unknown."""
    old, new = _index(before), _index(after)
    items = []
    for api, model in sorted(old.keys() | new.keys(), key=lambda k: (APIS.index(k[0]), k[1])):
        a, b = old.get((api, model), {}), new.get((api, model), {})
        fields = {k: {"before": a.get(k), "after": b.get(k)} for k in a | b if a.get(k) != b.get(k)}
        if fields:
            kind = "added" if not a else "removed" if not b else "changed"
            items.append({"id": model, "api": api, "kind": kind, "fields": fields})
    return items


def changes(items) -> str:
    out = ["# KYA · Изменения матрицы", ""]
    if not items:
        return "\n".join([*out, "Изменений нет."])
    out.extend(_GUIDE)
    for item in items:
        kind, fields = item["kind"], item["fields"]
        out += ["", f"## {_KIND[kind]} · `{item['id']}` · {_API[item['api']]}", ""]
        if kind == "changed":
            for key, pair in fields.items():
                a, b = pair["before"], pair["after"]
                if key in FEATURES:
                    a, b = _MARK[a], _MARK[b]
                if key == "chat_policy":
                    a, b = a or "—", b or "—"
                out.append(f"- {_LABEL[key]} · `{a}` → `{b}`")
        else:
            side = "after" if kind == "added" else "before"
            row = {key: pair[side] for key, pair in fields.items()}
            out += [f"`{row['source']}` · {row['as_of']} · режим `{row['mode']}`", ""]
            if "chat_policy" in row:
                out.append(f"- Ограничение Chat · {_CHAT[row['chat_policy']]}")
            for status, mark in _MARK.items():
                names = [_LABEL[k] for k in FEATURES if row[k] == status]
                if names:
                    out.append(f"- **{mark}** {' · '.join(names)}")
    return "\n".join(out)
