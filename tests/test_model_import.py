from copy import deepcopy

import pytest

from kya.catalog import FORMAT, Catalog
from kya.model_import import discover, draft

DAY = "2025-01-15"


def test_explicit_restrictions_override_generic_tool_and_thinking_support():
    model = spec(
        "anthropic",
        supports_function_calling=True,
        supports_tool_choice=True,
        supports_forced_tool_use=False,
        supports_adaptive_thinking=True,
        supports_reasoning=True,
        thinking_always_on=True,
    )
    (row,) = draft({"claude-test": model}, ["claude-test"], as_of=DAY)
    assert row["exclude"] == ["forced", "reasoning_off"]
    assert "choice" in row["check"] and row["mode"] == "adaptive"


@pytest.mark.parametrize(
    "row",
    [
        {"litellm_provider": "anthropic"},
        {"litellm_provider": "anthropic", "mode": "chat", "supported_input_modalities": ["audio"]},
        {"litellm_provider": "anthropic", "mode": "chat", "supported_input_modalities": ["text", 1]},
        {"litellm_provider": "anthropic", "mode": "chat", "thinking_always_on": "yes"},
    ],
)
def test_missing_text_input_and_bad_flags_are_not_imported(row):
    with pytest.raises(ValueError):
        draft({"claude-test": row}, ["claude-test"], as_of=DAY)


def spec(provider="openai", **fields):
    return {"litellm_provider": provider, "mode": "chat", **fields}


def test_snapshot_is_projected_onto_independent_rows_without_foreign_metadata():
    model = spec(
        supported_endpoints=["/v1/responses", "/v1/batch", "/v1/chat/completions"],
        supports_function_calling=True,
        supports_tool_choice=True,
        supports_native_streaming=True,
        supports_response_schema=False,
        supports_parallel_function_calling=False,
        supports_pdf_input=True,
        supports_vision=True,
        supports_reasoning=True,
        supports_none_reasoning_effort=True,
        max_tokens=1024,
        supports_prompt_caching=True,
        input_cost_per_token=42,
        source="discard",
        instructions="discard",
    )
    snapshot = {"fetched": DAY + "T12:00:00", "data": {"gpt-test-a": model, "ignored": None}}
    original = deepcopy(snapshot)
    rows = draft(snapshot, ["gpt-test-a"])
    expected = {
        "id": "gpt-test-a",
        "source": "litellm",
        "as_of": DAY,
        "check": ["text", "stream", "tools", "choice", "image", "pdf", "reasoning", "reasoning_off"],
        "exclude": ["parallel", "structured"],
        "mode": "effort",
    }
    assert rows == [dict(expected, api="chat"), dict(expected, api="responses")]
    rows[0]["check"].clear()
    rows[0]["exclude"].clear()
    assert rows[1] == dict(expected, api="responses")
    assert snapshot == original


def test_select_exact_native_ids_in_requested_order_and_do_not_borrow_flags():
    models = {
        "gemini-test": spec("vertex_ai", supports_pdf_input=False),
        "gemini/gemini-test": spec("gemini", supports_reasoning=True, supports_pdf_input=True),
        "claude-test": spec("anthropic"),
        "claude-test-latest": spec("anthropic", supports_vision=True),
        "gpt-test-b": spec(mode="responses"),
    }
    ids = ("claude-test", "gemini-test", "gpt-test-b")
    rows = draft(models, ids, as_of=DAY)
    assert [r["id"] for r in rows] == list(ids)
    assert [r["api"] for r in rows] == ["messages", "gemini", "responses"]
    assert [r["check"] for r in rows] == [["text"], ["text", "pdf", "reasoning"], ["text"]]
    assert all(r["exclude"] == [] and r["mode"] == "none" and r["as_of"] == DAY for r in rows)


def test_explicit_openai_endpoints_win_over_mode():
    model = spec(supported_endpoints=["/v1/responses", "/v1/batch"])
    assert [r["api"] for r in draft({"gpt": model}, ["gpt"], as_of=DAY)] == ["responses"]


@pytest.mark.parametrize(
    "name,record",
    [
        ("gpt-retired", spec(deprecation_date=DAY)),
        ("claude-alias-latest", spec("anthropic")),
        ("gemini-2.5-flash", spec("gemini")),
        ("gpt-audio", spec()),
    ],
)
def test_manual_draft_also_excludes_old_or_incompatible_models(name, record):
    key = "gemini/" + name if name.startswith("gemini-") else name
    with pytest.raises(ValueError):
        draft({key: record}, [name], as_of=DAY)


def test_catalog_validation_rejects_inconsistent_tool_flags():
    model = spec(supports_function_calling=False, supports_parallel_function_calling=True)
    with pytest.raises(ValueError):
        draft({"gpt": model}, ["gpt"], as_of=DAY)


@pytest.mark.parametrize(
    "flags,mode",
    [
        ({}, "none"),
        ({"supports_legacy_thinking": True}, "budget"),
        ({"supports_legacy_thinking": True, "supports_adaptive_thinking": True}, "adaptive"),
        ({"supports_adaptive_thinking": False}, "none"),
    ],
)
def test_claude_mode_requires_evidence(flags, mode):
    model = spec("anthropic", supports_reasoning=True, supports_none_reasoning_effort=True, **flags)
    (row,) = draft({"claude": model}, ["claude"], as_of=DAY)
    assert row["check"] == ["text", "reasoning"]
    assert row["mode"] == mode


def test_effort_off_is_independent_of_missing_or_false_reasoning():
    models = {
        "gpt-a": spec(supports_none_reasoning_effort=True),
        "gpt-b": spec(supports_reasoning=False, supports_none_reasoning_effort=True),
        "gpt-c": spec(supports_reasoning=True, supports_none_reasoning_effort=False),
    }
    rows = draft(models, list(models), as_of=DAY)
    assert [r["mode"] for r in rows] == ["none", "none", "effort"]
    assert [r["check"] for r in rows] == [["text"], ["text"], ["text", "reasoning"]]
    assert [r["exclude"] for r in rows] == [[], ["reasoning"], ["reasoning_off"]]


@pytest.mark.parametrize(
    "models",
    [
        {"gemini-x": spec("vertex_ai")},
        {"gemini-x": spec("gemini")},
        {"gemini/gemini-x": spec("vertex_ai")},
        {"gemini-x": spec(), "gemini/gemini-x": spec("gemini")},
        {"gemini/gemini-x-preview": spec("gemini")},
        {"gemini/gemini-x": spec("gemini", mode="embedding")},
        {"gemini/gemini-x": spec("gemini", supported_output_modalities=["audio"])},
        {"gemini-x": spec(mode="realtime")},
        {"gemini-x": spec(supported_endpoints=["/v1/realtime"])},
        {"gemini-x": spec(supported_endpoints="/v1/chat/completions")},
        {"gemini-x": spec(supported_endpoints=[])},
        {"gemini-x": spec(supported_endpoints=["/v1/responses", None])},
    ],
)
def test_requires_unambiguous_native_text_api(models):
    with pytest.raises(ValueError):
        draft(models, ["gemini-x"], as_of=DAY)


@pytest.mark.parametrize("value", [1, 0, "false", None, [], {}, "discard"])
@pytest.mark.parametrize("field", ["supports_vision", "supports_adaptive_thinking", "supports_reasoning"])
def test_flags_must_be_boolean(value, field):
    with pytest.raises(ValueError) as error:
        draft({"claude": spec("anthropic", **{field: value})}, ["claude"], as_of=DAY)
    assert "discard" not in str(error.value)


@pytest.mark.parametrize("ids", [None, [], "gpt", ["gpt", "gpt"], ["path/gpt"], ["sk-discard"], [None]])
def test_rejects_bad_ids_without_echoing_input(ids):
    with pytest.raises(ValueError) as error:
        draft({"gpt": spec(), "path/gpt": spec(), "sk-discard": spec()}, ids, as_of=DAY)
    assert "discard" not in str(error.value)


@pytest.mark.parametrize("stamp", [None, 42, "discard", "2025-02-29", "20250115", DAY + "T00:00:00"])
def test_raw_data_requires_an_explicit_calendar_date(stamp):
    with pytest.raises(ValueError) as error:
        draft({"gpt": spec()}, ["gpt"], as_of=stamp)
    assert "discard" not in str(error.value)


@pytest.mark.parametrize("stamp", [None, "discard", DAY + "T25:00:00", "2025-01-14T12:30:45Z"])
def test_cannot_redate_wrapped_snapshot(stamp):
    with pytest.raises(ValueError) as error:
        draft({"fetched": stamp, "data": {"gpt": spec()}}, ["gpt"], as_of=DAY)
    assert "discard" not in str(error.value)


@pytest.mark.parametrize("snapshot", [None, [], {}, {"fetched": DAY, "data": []}, {"fetched": DAY}])
def test_malformed_snapshot_is_rejected(snapshot):
    with pytest.raises(ValueError):
        draft(snapshot, ["gpt"], as_of=DAY)


def test_discover_only_new_pairs_without_copying_metadata_or_updating_catalog():
    old = {"gpt-test-a": spec(supports_native_streaming=False), "claude-old": spec("anthropic")}
    catalog = Catalog.read({"format": FORMAT, "models": draft(old, list(old), as_of="2025-01-01")})
    before = catalog.export()
    models = {
        "data": None,
        "gpt-test-a": spec(
            supported_endpoints=["/v1/responses", "/v1/chat/completions"], supports_native_streaming=True
        ),
        "gpt-test-a-preview": spec(supported_endpoints=["/v1/responses", "/v1/chat/completions"]),
        "claude-old": spec("anthropic", supports_vision=True),
        "gemini-future": spec("vertex_ai"),
        "gemini/gemini-future": spec("gemini", supports_vision=True, source="discard"),
        "claude-future": spec("anthropic", supports_reasoning=True),
    }
    snapshot = {"data": models, "fetched": DAY + "T12:00:00Z"}
    assert discover(snapshot, catalog) == [
        {"id": "claude-future", "api": "messages", "as_of": DAY},
        {"id": "gemini-future", "api": "gemini", "as_of": DAY},
        {"id": "gpt-test-a", "api": "responses", "as_of": DAY},
        {"id": "gpt-test-a-preview", "api": "chat", "as_of": DAY},
        {"id": "gpt-test-a-preview", "api": "responses", "as_of": DAY},
    ]
    assert catalog.export() == before
    assert discover(old, catalog, as_of=DAY) == []


def test_discover_filters_native_families_and_ignores_invalid_entries():
    allowed = ["o1", "o1-mini", "o3", "o3-pro", "o4-mini", "o4-mini-example"]
    models = {
        **{name: spec() for name in allowed},
        "o13": spec(),
        "o3turbo": spec(),
        "o4-minimal": spec(),
        "o4": spec(),
        "gpt-": spec(),
        "gpt-other/alias": spec(),
        "gpt-sk-discard": spec(),
        "gpt-missing": None,
        "gpt-bad": spec(supports_tool_choice="false"),
        "gpt-realtime": spec(mode="realtime"),
        "gpt-vertex": spec("vertex_ai"),
        "gpt-wrong": spec("anthropic"),
        "claude-wrong": spec(),
        "gemini-bare": spec("gemini"),
        "gemini/gemma-3": spec("gemini"),
        "gemini/gemini-audio": spec("gemini", supported_output_modalities=["audio"]),
        "gemini/gemini-vertex": spec("vertex_ai"),
    }
    rows = discover(models, Catalog(()), as_of=DAY)
    assert rows == [{"id": name, "api": "chat", "as_of": DAY} for name in allowed]


@pytest.mark.parametrize(
    "snapshot",
    [None, [], {}, {"unknown": {}}, {"data": {}, "fetched": DAY}, {"data": {"gpt-x": spec()}}],
)
def test_discover_distinguishes_invalid_snapshot_from_no_new_models(snapshot):
    with pytest.raises(ValueError):
        discover(snapshot, Catalog(()), as_of=DAY)


def test_discover_requires_date_for_raw_map_even_without_matches():
    models = {"unrelated": spec("other")}
    with pytest.raises(ValueError):
        discover(models, Catalog(()))
    assert discover(models, Catalog(()), as_of=DAY) == []
