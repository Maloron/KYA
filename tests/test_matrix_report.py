import json

from kya.matrix_report import changes, diff, markdown


def model(api="chat", name="example", **kwargs):
    return {
        "id": name,
        "api": api,
        "source": "local",
        "as_of": "2025-01-01",
        "mode": "none",
        "check": ["text", "usage", "limits"],
        "exclude": [],
        **kwargs,
    }


def doc(*models):
    return {"format": "kya.models/1", "models": list(models)}


def test_matrix_orders_apis_and_links_rows_to_dated_sources():
    rows = [
        model("gemini", "gemini-a", mode="level", check=["text", "usage", "limits", "reasoning"]),
        model("responses", source="other", as_of="2025-01-02", exclude=["stream"]),
        model("chat", check=["text", "usage", "limits", "stream", "reasoning"]),
        model("messages", "claude-a"),
    ]
    report = markdown(doc(*rows))
    assert report == markdown(doc(*reversed(rows)))
    assert (
        report.index("## Claude Messages")
        < report.index("## OpenAI Chat")
        < report.index("## OpenAI Responses")
    )
    assert report.index("## OpenAI Responses") < report.index("## Gemini")
    assert "1. `local` · 2025-01-01" in report and "2. `other` · 2025-01-02" in report
    assert "Для всех моделей · Текст **+** · Счётчики токенов **+** · Лимиты ответа **+**" in report
    assert "план проверок" in report and "обе проверки пропускаются" in report
    lines = [line for line in report.splitlines() if line.startswith("| `")]
    assert lines[0].startswith("| `claude-a` | ? |")
    assert lines[1].startswith("| `example` | + |") and lines[1].endswith("| + | ? | `none` | 1 |")
    assert lines[2].startswith("| `example` | − |") and lines[2].endswith("| `none` | 2 |")
    assert lines[3].endswith("| `level` | 1 |")


def test_matrix_keeps_differing_usage_and_limits_in_table():
    report = markdown(doc(model(name="a"), model(name="b", check=["text"], exclude=["limits"])))
    assert "| Счётчики токенов | Лимиты ответа |" in report
    assert "| ? | − | `none` |" in report
    assert "| + | + | `none` |" in report


def test_example_dates_are_marked_only_for_example_rows():
    assert "Дата условная" in markdown(doc(model(source="example")))
    assert "Дата условная" not in markdown(doc(model(source="review")))


def test_diff_ignores_all_list_ordering():
    a = model(exclude=["image", "pdf"])
    b = model("responses")
    reorder = {**a, "check": a["check"][::-1], "exclude": a["exclude"][::-1]}
    assert diff(doc(a, b), doc(b, reorder)) == []
    assert "Изменений нет" in changes([])


def test_diff_distinguishes_deleted_flags_from_explicit_restrictions_and_preserves_metadata():
    old = model(mode="effort", check=["text", "stream", "reasoning"], exclude=["pdf", "image"])
    new = model(
        source="check", as_of="2025-02-01", check=["text", "image", "reasoning"], exclude=["stream"]
    )
    items = diff(doc(old, model("responses")), doc(model("responses"), new))
    assert len(items) == 1
    item = items[0]
    assert (item["api"], item["id"], item["kind"]) == ("chat", "example", "changed")
    assert item["fields"] == {
        "source": {"before": "local", "after": "check"},
        "as_of": {"before": "2025-01-01", "after": "2025-02-01"},
        "mode": {"before": "effort", "after": "none"},
        "stream": {"before": "check", "after": "exclude"},
        "image": {"before": "exclude", "after": "check"},
        "pdf": {"before": "exclude", "after": "unknown"},
    }
    report = changes(json.loads(json.dumps(items)))
    assert "Источник · `local` → `check`" in report and "PDF · `−` → `?`" in report
    assert "Режим · `effort` → `none`" in report


def test_api_switch_is_removal_and_addition_with_full_state():
    items = diff(doc(model()), doc(model("responses", exclude=["pdf"])))
    assert [(i["api"], i["kind"]) for i in items] == [("chat", "removed"), ("responses", "added")]
    assert items[0]["fields"]["pdf"] == {"before": "unknown", "after": None}
    assert items[1]["fields"]["pdf"] == {"before": None, "after": "exclude"}
    report = changes(items)
    assert "Удалена · `example` · OpenAI Chat" in report
    assert "Добавлена · `example` · OpenAI Responses" in report
    assert "2025-01-01" in report and "**−** PDF" in report
