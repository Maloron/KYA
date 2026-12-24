"""Synthetic, fully local native usage and cache accounting examples."""

import json
from copy import deepcopy

import pytest

from kya import Request, Target, contract, usage
from kya.contract import APIS
from kya.meter import cache_summary, normalize
from kya.usage import SHORT, _request, demo_reply


def reply(api):
    body = _request(api, "model-a", SHORT, 128)
    return demo_reply(Request(Target("offline", api, "model-a"), "usage.json", 1, False, body))


def claude(**values):
    return normalize("messages", {"usage": {"input_tokens": 2, "output_tokens": 3, **values}}, 128)


def unknown(row, status):
    assert row["usage_status"] == status
    assert len(row) == 8
    assert all(value is None for key, value in row.items() if key != "usage_status")


@pytest.mark.parametrize("api", APIS)
def test_compatible_with_usage_demo_no_secret_payload_or_assumed_cache_zero(api):
    raw = reply(api)
    raw["provider_info"] = {"text": "private"}
    before = deepcopy(raw)
    result = normalize(api, raw, 128)
    assert raw == before
    assert result == {
        "usage_status": "ok",
        "input_tokens": 12,
        "output_tokens": 3,
        "read_tokens": None,
        "write_tokens": None,
        "write_1h_tokens": 0,
        "reasoning_tokens": 0 if api == "gemini" else None,
        "tool_tokens": 0,
    }
    assert "private" not in json.dumps(result)
    unknown(normalize(api, raw, 2), "invalid")
    unknown(normalize(api, dict(raw, error={"message": "private"}), 128), "invalid")
    key = "usageMetadata" if api == "gemini" else "usage"
    for bad in (None, {}, {key: None}, {key: {}}, {key: []}):
        unknown(normalize(api, bad, 128), "invalid" if bad is None or bad == {key: []} else "missing")


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_openai_subsets_never_double_count(api):
    raw = reply(api)
    inp, out = ("prompt", "completion") if api == "chat" else ("input", "output")
    read = raw["usage"][f"{inp}_tokens_details"] = {"cached_tokens": 10}
    reasoning = raw["usage"][f"{out}_tokens_details"] = {"reasoning_tokens": 2}
    row = normalize(api, raw, 3)
    assert row["input_tokens"] == 12 and row["read_tokens"] == 10
    assert row["output_tokens"] == 3 and row["reasoning_tokens"] == 2
    reasoning["reasoning_tokens"] = 3
    unknown(normalize(api, raw, 3), "invalid")
    reasoning["reasoning_tokens"] = 0
    read["cached_tokens"] = 13
    unknown(normalize(api, raw, 3), "invalid")
    read["cached_tokens"] = 0
    assert normalize(api, raw, 3)["read_tokens"] == 0
    raw["usage"]["total_tokens"] = 14
    unknown(normalize(api, raw, 3), "invalid")
    del raw["usage"]["total_tokens"]
    unknown(normalize(api, raw, 3), "missing")


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_cache_splits_count_repeated_aliases_once_and_validate_mirrors(api):
    from kya.billing import price

    raw = reply(api)
    key, other = ("prompt", "input") if api == "chat" else ("input", "prompt")
    details = raw["usage"][key + "_tokens_details"] = {
        "cached_tokens": 2,
        "cached_read_tokens": 2,
        "cache_write_tokens": 7,
        "cached_write_tokens": 7,
    }
    row = normalize(api, raw, 128)
    assert row["input_tokens"] == 12 and row["read_tokens"] == 2 and row["write_tokens"] == 7
    rates = {"input": "2", "read": "1", "output": "4"}
    assert price(rates, dict(row, api=api))["cost_status"] == "missing_rate"
    assert price(rates | {"write": "3"}, dict(row, api=api))["expected_usd"] == "0.000041"
    del details["cached_tokens"], details["cache_write_tokens"]
    assert normalize(api, raw, 128) == row
    raw["usage"][other + "_tokens_details"] = {"cache_write_tokens": 6}
    unknown(normalize(api, raw, 128), "invalid")
    with pytest.raises(contract.Violation, match="usage_subset"):
        usage.usage(api, "sample", lambda _: raw)
    del raw["usage"][key + "_tokens_details"]
    assert normalize(api, raw, 128)["write_tokens"] is None


@pytest.mark.parametrize(
    "details",
    [
        {"cached_read_tokens": 1, "cached_tokens": 0},
        {"cached_write_tokens": 2, "cache_write_tokens": 3},
        {"cached_tokens": 9, "cache_write_tokens": 4},
        {"cache_write_tokens": False},
        {"cached_write_tokens": 1.0},
        {"cached_read_tokens": -1},
    ],
)
def test_cache_extensions_reject_conflicts_and_invalid_types(details):
    raw = reply("responses")
    raw["usage"]["input_tokens_details"] = details
    unknown(normalize("responses", raw, 128), "invalid")


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_openai_mirrors_check_individual_fields_even_when_both_sums_match(api):
    raw = reply(api)
    block = raw["usage"]
    block.update(
        prompt_tokens=12,
        completion_tokens=3,
        input_tokens=12,
        output_tokens=3,
        prompt_tokens_details={"cached_tokens": 4},
        input_tokens_details={"cached_tokens": 4},
        completion_tokens_details={"reasoning_tokens": 1},
        output_tokens_details={"reasoning_tokens": 1},
    )
    row = normalize(api, raw, 128)
    assert row["usage_status"] == "ok" and row["read_tokens"] == 4 and row["reasoning_tokens"] == 1
    for conflict in (
        {"input_tokens": 11, "output_tokens": 4},
        {"input_tokens_details": {"cached_tokens": 3}},
        {"completion_tokens_details": {"reasoning_tokens": 0}},
        {"prompt_tokens_details": {"cached_tokens": 4.0}},
        {"output_tokens_details": {"reasoning_tokens": True}},
        {"output_tokens_details": []},
        {"completion_tokens": 3.0},
    ):
        unknown(normalize(api, {"usage": block | conflict}, 128), "invalid")


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_openai_mirror_only_never_fills_missing_native_counter(api):
    raw = reply(api)
    block = raw["usage"]
    inp, out = ("input", "output") if api == "chat" else ("prompt", "completion")
    block[inp + "_tokens_details"] = {"cached_tokens": 4}
    block[out + "_tokens_details"] = {"reasoning_tokens": 1}
    row = normalize(api, raw, 128)
    assert row["usage_status"] == "ok" and row["read_tokens"] is row["reasoning_tokens"] is None
    unknown(
        normalize(api, {"usage": block | {inp + "_tokens_details": {"cached_tokens": 13}}}, 128), "invalid"
    )
    unknown(
        normalize(api, {"usage": block | {out + "_tokens_details": {"reasoning_tokens": 3}}}, 128),
        "invalid",
    )
    block.pop("prompt_tokens" if api == "chat" else "input_tokens")
    block[inp + "_tokens"] = 12
    unknown(normalize(api, raw, 128), "missing")
    block["output_tokens"] = 4
    block["completion_tokens"] = 3
    unknown(normalize(api, raw, 128), "invalid")


def test_gemini_absent_thoughts_requires_reconciled_total_including_tools():
    raw = reply("gemini")
    raw["usageMetadata"].update(toolUsePromptTokenCount=4, totalTokenCount=19)
    row = normalize("gemini", raw, 3)
    assert row["reasoning_tokens"] == 0 and row["tool_tokens"] == 4 and row["output_tokens"] == 3
    raw["usageMetadata"]["totalTokenCount"] = 20
    unknown(normalize("gemini", raw, 4), "invalid")
    del raw["usageMetadata"]["totalTokenCount"]
    unknown(normalize("gemini", raw, 4), "missing")


def test_gemini_distinct_tool_input_thoughts_and_cached_prompt():
    raw = reply("gemini")
    usage = raw["usageMetadata"]
    usage.update(
        cachedContentTokenCount=7, thoughtsTokenCount=10, toolUsePromptTokenCount=4, totalTokenCount=29
    )
    row = normalize("gemini", raw, 13)
    assert row["input_tokens"] == 12 and row["read_tokens"] == 7 and row["tool_tokens"] == 4
    assert row["output_tokens"] == 13 and row["reasoning_tokens"] == 10
    unknown(normalize("gemini", raw, 12), "invalid")
    usage["totalTokenCount"] = 25
    unknown(normalize("gemini", raw, 13), "invalid")
    usage.update(totalTokenCount=29, cachedContentTokenCount=13)
    unknown(normalize("gemini", raw, 13), "invalid")
    usage.update(totalTokenCount=26, cachedContentTokenCount=0, candidatesTokenCount=0)
    unknown(normalize("gemini", raw, 13), "invalid")


@pytest.mark.parametrize("aggregate", [False, True])
def test_claude_ttl_partition_without_double_count_or_mutation(aggregate):
    block = {
        "input_tokens": 0,
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 1},
        "cache_read_input_tokens": 40,
        "cache_creation": {"ephemeral_5m_input_tokens": 12, "ephemeral_1h_input_tokens": 7},
    }
    if aggregate:
        block["cache_creation_input_tokens"] = 19
    before = deepcopy(block)
    result = normalize("messages", {"usage": block}, 4)
    assert block == before
    assert result["input_tokens"] == 59 and result["output_tokens"] == 4
    assert result["write_tokens"] == 19 and result["write_1h_tokens"] == 7
    assert result["read_tokens"] == 40 and result["reasoning_tokens"] == 1
    block["cache_creation_input_tokens"] = 20
    unknown(normalize("messages", {"usage": block}, 4), "invalid")


def test_claude_missing_creation_read_and_explicit_zero_are_distinct():
    unknown(claude(input_tokens=0), "missing")
    unknown(claude(input_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0), "invalid")
    row = claude(input_tokens=0, cache_creation={"ephemeral_5m_input_tokens": 50})
    assert row["input_tokens"] == row["write_tokens"] == 50 and row["read_tokens"] is None
    row = claude(input_tokens=0, cache_read_input_tokens=32)
    assert row["input_tokens"] == row["read_tokens"] == 32 and row["write_tokens"] is None
    assert row["write_1h_tokens"] == 0


def test_new_ttl_is_not_silently_billed_as_short_creation_and_totals_must_agree():
    unknown(claude(cache_creation={"ephemeral_30m_input_tokens": 15}), "invalid")
    unknown(claude(cache_creation_input_tokens=15, total_tokens=5), "invalid")
    assert claude(cache_creation_input_tokens=15, total_tokens=20)["input_tokens"] == 17


@pytest.mark.parametrize("bad", [True, -1, 0.1, 1.0, "0", None, [], {}, 2**65])
def test_no_counter_coercion_or_partially_accepted_totals(bad):
    unknown(claude(cache_read_input_tokens=bad), "invalid")
    unknown(claude(cache_creation={"ephemeral_5m_input_tokens": bad}), "invalid")
    unknown(claude(cache_creation={"ephemeral_1h_input_tokens": bad}), "invalid")
    unknown(claude(cache_creation_input_tokens=bad), "invalid")
    raw = reply("chat")
    raw["usage"]["prompt_tokens_details"] = {"cached_tokens": bad}
    unknown(normalize("chat", raw, 3), "invalid")
    raw = reply("gemini")
    raw["usageMetadata"]["toolUsePromptTokenCount"] = bad
    unknown(normalize("gemini", raw, 3), "invalid")
    unknown(normalize("chat", reply("chat"), bad), "invalid")


def test_oversized_consistent_counters_and_totals_cannot_enter_ledger():
    raw = reply("responses")
    raw["usage"].update(input_tokens=2**65, total_tokens=2**65 + 3)
    unknown(normalize("responses", raw, 4), "invalid")
    unknown(claude(cache_creation_input_tokens=2**30, cache_read_input_tokens=2**30), "invalid")


def test_request_and_token_weighted_shares_use_different_denominators():
    rows = [
        claude(input_tokens=10, cache_read_input_tokens=80, cache_creation_input_tokens=10),
        claude(input_tokens=900, cache_read_input_tokens=0, cache_creation_input_tokens=0),
        normalize("messages", {}, 128),
        claude(cache_read_input_tokens=-1),
    ]
    assert cache_summary(iter(rows)) == {
        "successful": 4,
        "valid_usage": 2,
        "missing_usage": 1,
        "invalid_usage": 1,
        "read_known": 2,
        "read_unknown": 0,
        "hits": 1,
        "hit_rate_pct": 50,
        "read_tokens": 80,
        "input_tokens": 1000,
        "read_share_pct": 8,
        "lower_bound": False,
        "write_known": 2,
        "write_unknown": 0,
        "write_tokens": 10,
    }


def test_partial_coverage_preserves_denominators_and_independent_writes():
    rows = [claude(cache_read_input_tokens=4), claude(cache_creation_input_tokens=2)]
    stats = cache_summary(rows)
    assert stats["valid_usage"] == 2 and stats["hits"] == 1 and stats["hit_rate_pct"] == 50
    assert stats["read_tokens"] == 4 and stats["input_tokens"] == 10 and stats["read_share_pct"] == 40
    assert stats["lower_bound"] and stats["read_known"] == stats["read_unknown"] == 1
    assert stats["write_known"] == stats["write_unknown"] == 1 and stats["write_tokens"] == 2


def test_absent_cache_coverage_never_becomes_zero_percent():
    for rows in ([], [claude()], [claude(input_tokens=0)], [claude(input_tokens=-1)]):
        stats = cache_summary(rows)
        assert (
            stats["hits"]
            is stats["hit_rate_pct"]
            is stats["read_tokens"]
            is stats["read_share_pct"]
            is None
        )
        assert stats["write_tokens"] is None and not stats["lower_bound"]
    stats = cache_summary([claude(cache_read_input_tokens=0, cache_creation_input_tokens=0)])
    assert stats["hits"] == stats["hit_rate_pct"] == stats["read_share_pct"] == stats["write_tokens"] == 0
