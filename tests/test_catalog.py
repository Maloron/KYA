import json

import pytest

from kya import Catalog, Scenario, Target, demo, load_catalog, plan, profile, run_suite
from kya.__main__ import main
from kya.catalog import FEATURES, FORMAT, update


def entry(**options):
    return {
        "id": "model-1",
        "api": "chat",
        "source": "fixture",
        "as_of": "2025-01-01",
        "check": ["text"],
        "exclude": [],
        "mode": "none",
    } | options


def read(*rows):
    return Catalog.read({"format": FORMAT, "models": list(rows)})


def test_bundled_models_are_exact_and_round_trip():
    rules = load_catalog()
    expected = {
        "messages": {"claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-5"},
        "chat": {"gpt-5.4-mini", "gpt-6.1-terra"},
        "responses": {"gpt-5.4-mini", "gpt-6.3-astra"},
        "gemini": {"gemini-3.8-flash", "gemini-4-carbon"},
    }
    assert {(r.api, r.id) for r in rules.entries} >= {
        (api, model) for api, names in expected.items() for model in names
    }
    assert all(r.source != "example" and "text" in r.check for r in rules.entries)
    assert Catalog.read(json.loads(rules.export())) == rules
    rows = rules.document()["models"]
    for row in rows:
        row["check"].reverse()
    assert read(*reversed(rows)).revision == rules.revision


@pytest.mark.parametrize(
    "changes",
    [
        {"check": ["text", "text"]},
        {"check": ["text", "streaming"]},
        {"check": ["text", 1]},
        {"check": []},
        {"exclude": ["text"]},
        {"exclude": None},
        {"exclude": ["image", "image"]},
        {"api": "anthropic"},
        {"source": "https://host"},
        {"id": "*"},
        {"id": "sk-example"},
        {"as_of": "2025-02-29"},
        {"as_of": "20250101"},
        {"mode": "effort"},
        {"check": ["text", "reasoning"], "mode": "adaptive"},
        {"mode": []},
        {"extra": 0},
        {"check": ["text", "choice"], "exclude": ["tools"]},
        {"check": ["text", "reasoning_off"]},
        {"check": ["text", "reasoning", "reasoning_off"], "api": "gemini", "mode": "level"},
    ],
)
def test_bad_row_rejected(changes):
    with pytest.raises(ValueError):
        read(entry(**changes))


def test_invalid_catalog_and_duplicate_json_fields(tmp_path):
    with pytest.raises(ValueError):
        read(entry(), entry())
    with pytest.raises(ValueError):
        read()
    with pytest.raises(ValueError):
        Catalog.read({"format": "future", "models": [entry()]})
    path = tmp_path / "c.json"
    path.write_text('{"format":"kya.models/1","models":[],"models":[]}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_catalog(path)


def test_draft_does_not_replace_other_rows_or_downgrade_dates():
    current = read(entry(), entry(api="responses"))
    candidate = update(current, [entry(check=["text", "stream"])])
    assert len(candidate.entries) == 2 and candidate.revision != current.revision
    assert candidate.entries[1] == current.entries[1]
    assert "stream" not in current.entries[0].check
    with pytest.raises(ValueError):
        update(current, [entry(as_of="2024-12-01")])


def test_unknown_version_api_and_prefix_are_never_inferred():
    rules = read(entry())
    targets = [
        Target("a", "chat", "model-1-v2"),
        Target("b", "responses", "model-1"),
        Target("c", "chat", "vendor/model-1"),
        Target("d", "chat", "MODEL-1"),
    ]
    result = run_suite(targets, {}, max_calls=0, catalog=rules, reference="a")
    assert result["calls"] == result["plan"]["max_calls"] == 0
    assert len(result["rows"]) == 24
    for row in result["rows"]:
        assert row["status"] == "SKIPPED" and not row["http"]
        assert row["reason"] == ("unknown_api" if row["target"] == "b" else "unknown_model")
        assert row.get("comparison") in (None, "NOT_COMPARABLE")


def test_skip_has_no_cost_and_is_not_a_failed_comparison():
    cases = profile("extended")
    rules = read(entry(check=["text", "tools", "reasoning"], exclude=["pdf"]))
    targets = [Target(name, "chat", "model-1") for name in ("ref", "other")]
    cost = plan(targets, cases, catalog=rules)
    assert cost["max_calls"] == 8
    spec = cost["by_target"]["other"]
    assert spec["run"] == ["text.json", "dialogue.json"]
    assert spec["skip"]["pdf.sse"] == "excluded/pdf"
    assert spec["skip"]["image.json"] == "unknown/image"
    assert spec["skip"]["reasoning.json"] == "unknown/mode"
    assert spec["skip"]["tool.json"] == "unknown/choice"
    calls = []

    def send(request):
        calls.append(request)
        return demo.transport(request)

    opts = {"catalog": rules, "scenarios": cases, "reference": "ref"}
    with pytest.raises(ValueError):
        run_suite(targets, dict.fromkeys(cost["targets"], send), max_calls=7, **opts)
    assert not calls
    result = run_suite(targets, dict.fromkeys(cost["targets"], send), max_calls=8, **opts)
    assert result["plan"] == cost and result["calls"] == len(calls) == 8
    for row in result["rows"]:
        if row["target"] == "other":
            assert row["comparison"] == ("NOT_COMPARABLE" if row["status"] == "SKIPPED" else "PASS")


def test_same_model_different_api_and_mixed_targets_get_independent_plans():
    rules = read(
        entry(),
        entry(api="responses", check=["text", "stream", "image"]),
        entry(id="model-2", check=["text", "pdf"]),
    )
    targets = [
        Target("a", "chat", "model-1"),
        Target("b", "responses", "model-1"),
        Target("c", "chat", "model-2"),
    ]
    cases = profile("extended")
    result = run_suite(
        targets,
        dict.fromkeys("abc", demo.transport),
        scenarios=cases,
        max_calls=19,
        catalog=rules,
        reference="a",
    )
    assert result["calls"] == result["plan"]["max_calls"] == 19
    assert [v["max_calls"] for v in result["plan"]["by_target"].values()] == [4, 10, 5]
    assert all(r["comparison"] == "NOT_COMPARABLE" for r in result["rows"] if r["target"] != "a")


def test_full_capabilities_cover_every_builtin_and_opt_out_does_not_change_old_plans():
    cases = profile("extended")
    rules = read(entry(check=list(FEATURES), mode="effort"))
    targets = [Target("a", "chat", "model-1")]
    cost = plan(targets, cases, catalog=rules)
    assert cost["max_calls"] == 39 and not cost["by_target"]["a"]["skip"]
    assert plan(targets, cases)["max_calls"] == 39
    assert plan(targets)["max_calls"] == 8 and "catalog" not in plan(targets)
    unknown = Scenario("new_check.json", 1, lambda *_: None)
    assert plan(targets, [unknown], catalog=rules)["max_calls"] == 0


def test_all_bundled_entries_and_protocols_with_local_peers():
    rules = load_catalog()
    cases = profile("extended")
    targets = [Target(f"t{i}", row.api, row.id) for i, row in enumerate(rules.entries)]
    cost = plan(targets, cases, catalog=rules)
    result = run_suite(
        targets,
        dict.fromkeys(cost["targets"], demo.transport),
        max_calls=cost["max_calls"],
        scenarios=cases,
        catalog=rules,
    )
    assert result["calls"] == cost["max_calls"]
    assert len(result["rows"]) == len(targets) * len(cases)
    assert {r["status"] for r in result["rows"]} == {"PASS", "SKIPPED"}
    assert all(row["calls"] == 0 for row in result["rows"] if row["status"] == "SKIPPED")


@pytest.mark.parametrize(
    "api,model,mode,off",
    [
        ("messages", "claude-haiku-4-5", "budget", None),
        ("messages", "claude-haiku-5-5", "adaptive", None),
        ("messages", "claude-sonnet-5-6", "adaptive", "excluded/reasoning_off"),
        ("gemini", "gemini-3.8-flash", "level", "excluded/reasoning_off"),
        ("gemini", "gemini-4-carbon", "level", "excluded/reasoning_off"),
        ("responses", "gpt-6.3-astra", "effort", "excluded/reasoning_off"),
        ("chat", "gpt-5.4-mini", "effort", None),
    ],
)
def test_actual_matrix_couples_mode_and_eligibility(api, model, mode, off):
    seen = []

    def send(req):
        seen.append(req)
        return demo.transport(req)

    cases = [c for c in profile("extended") if c.name.startswith("reasoning")]
    report = run_suite(
        [Target("a", api, model)], {"a": send}, max_calls=4, scenarios=cases, catalog=load_catalog()
    )
    info = report["plan"]["by_target"]["a"]
    assert info["mode"] == mode and info["skip"].get("reasoning_off.json") == off
    assert len(seen) == (2 if off else 4)
    assert {req.stream for req in seen} == {True, False}
    assert all(row["status"] in ("PASS", "SKIPPED") for row in report["rows"])


@pytest.mark.parametrize(
    "api,mode",
    [("messages", "adaptive"), ("gemini", "level_high"), ("gemini", "level")],
)
def test_custom_reasoning_mode_without_stream_support(api, mode):
    seen = []

    def send(req):
        seen.append(req)
        return demo.transport(req)

    rules = read(entry(api=api, mode=mode, check=["text", "reasoning"], exclude=["reasoning_off"]))
    cases = [c for c in profile("extended") if c.name.startswith("reasoning")]
    report = run_suite(
        [Target("a", api, "model-1")], {"a": send}, max_calls=1, scenarios=cases, catalog=rules
    )
    info = report["plan"]["by_target"]["a"]
    assert info["skip"]["reasoning.sse"] == "unknown/stream"
    assert info["skip"]["reasoning_off.json"] == "excluded/reasoning_off"
    assert len(seen) == 1 and report["rows"][0]["status"] == "PASS"
    body = seen[0].body
    if mode == "adaptive":
        assert body["thinking"] == {"type": "adaptive"}
    if mode in ("level", "level_high"):
        assert body["generationConfig"]["thinkingConfig"] == {
            "thinkingLevel": "HIGH" if mode == "level_high" else "MEDIUM",
            "includeThoughts": True,
        }


@pytest.mark.parametrize("api", ["messages", "chat", "responses", "gemini"])
def test_auto_and_none_survive_a_forced_tool_prohibition(api):
    rules = read(entry(api=api, check=["text", "stream", "tools", "choice"], exclude=["forced"]))
    p = plan([Target("a", api, "model-1")], profile("extended"), catalog=rules)["by_target"]["a"]
    assert {"auto.json", "no_tool.json", "no_tool.sse"} <= set(p["run"])
    for case in (
        "required.json",
        "parallel.sse",
        "parallel.json",
        "tool.json",
        "tool.sse",
        "refs.json",
        "refs.sse",
    ):
        assert p["skip"][case] == "excluded/forced"


def test_limit_depends_on_usage_but_reject_limit_does_not():
    rules = read(entry(check=["text", "limits"], exclude=["usage"]))
    p = plan([Target("a", "chat", "model-1")], profile("extended"), catalog=rules)["by_target"]["a"]
    assert p["skip"]["limit.json"] == "excluded/usage"
    assert "reject_limit.json" in p["run"]


def test_custom_case_cannot_borrow_a_builtin_name():
    cases = [Scenario("text.json", 1, lambda *_: pytest.fail("unexpected call"))]
    rules = read(entry())
    report = run_suite([Target("a", "chat", "model-1")], {}, max_calls=0, scenarios=cases, catalog=rules)
    assert report["rows"][0]["reason"] == "unknown_scenario"


def test_matrix_prints_in_a_legacy_windows_pipe(monkeypatch):
    import io
    import sys

    raw = io.BytesIO()
    pipe = io.TextIOWrapper(raw, encoding="cp1251")
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", pipe)
        assert main(["matrix"]) == 0
        pipe.flush()
    assert "Матрица" in raw.getvalue().decode("utf-8")


def test_model_specific_tool_constraints_do_not_cross_apis():
    cases = profile("extended")
    rules = load_catalog()

    def allocation(api, model):
        return rules.allocation(Target("a", api, model), cases)[0]

    assert allocation("messages", "claude-opus-5-5")["skip"]["tool.json"] == "excluded/forced"
    assert "auto.json" in allocation("messages", "claude-opus-5-5")["run"]
    assert allocation("chat", "gpt-6.1-terra")["skip"]["tool.sse"] == "excluded/tools"
    assert "tool.sse" in allocation("responses", "gpt-6.1-terra")["run"]
    assert not allocation("chat", "gemini-3.8-flash")["run"]


def test_cli_plan_suite_and_unknown(capsys):
    args = ["--api", "gemini", "--model", "gemini-3.8-flash", "--profile", "extended"]
    assert main(["plan", *args, "--matrix", "--target", "a", "--json"]) == 0
    base = json.loads(capsys.readouterr().out)["plan"]
    assert main(["suite", *args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)["suite"]
    assert data["calls"] == base["max_calls"]
    assert all(r["status"] in ("PASS", "SKIPPED") for r in data["rows"])
    assert main(["suite", "--api", "gemini", "--model", "missing"]) == 1
    assert "unknown_model" in capsys.readouterr().out
    assert main(["suite", "--model", "missing"]) == 2


def test_cli_add_model_and_inspect_diff_offline(tmp_path, capsys):
    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps({"gpt-example": {"litellm_provider": "openai", "mode": "chat", "supports_vision": True}})
    )
    dest = tmp_path / "candidate.json"
    args = ["--litellm", str(raw), "--as-of", "2025-12-01"]
    assert main(["draft", *args, "--model", "gpt-example", "--out", str(dest)]) == 0
    assert main(["matrix", "--diff", str(dest), "--json"]) == 0
    items = json.loads(capsys.readouterr().out)
    assert [(item["kind"], item["id"], item["api"]) for item in items] == [("added", "gpt-example", "chat")]
    assert main(["matrix", "--catalog", str(dest), "--json"]) == 0
    assert Catalog.read(json.loads(capsys.readouterr().out)) == load_catalog(dest)
    assert main(["suite", "--api", "chat", "--model", "gpt-example", "--catalog", str(dest)]) == 0
    assert "SKIPPED" in capsys.readouterr().out
    assert main(["draft", *args, "--model", "gpt-example", "--out", str(dest)]) == 2
    assert load_catalog().revision != load_catalog(dest).revision


def test_discovery_and_draft_keep_an_existing_manual_pair_until_explicit_refresh(tmp_path, capsys):
    base = tmp_path / "base.json"
    original = read(entry(id="gpt-example", exclude=["image"]))
    base.write_text(original.export())
    raw = tmp_path / "snapshot.json"
    row = {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_vision": True,
        "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
    }
    raw.write_text(json.dumps({"fetched": "2025-02-01T00:00:00", "data": {"gpt-example": row}}))
    args = ["--litellm", str(raw), "--catalog", str(base), "--json"]
    assert main(["discover", *args]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"id": "gpt-example", "api": "responses", "as_of": "2025-02-01"}
    ]
    for flags in ([], ["--refresh"]):
        assert main(["draft", *args, "--model", "gpt-example", *flags]) == 0
        parts = Catalog.read(json.loads(capsys.readouterr().out)).entries
        assert len(parts) == 2 and "image" in parts[1].check
        assert ("image" in parts[0].check) == bool(flags)
        assert load_catalog(base) == original
