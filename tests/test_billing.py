"""Local unit prices and reconciliation with synthetic, deidentified statements."""

import json
from decimal import localcontext

import pytest

from kya.billing import price, reconcile, sum_usd, validate_tariff
from kya.meter import normalize

RATES = {"input": "2", "output": "10", "read": "0.5"}
FIRST, SECOND = "ab" * 32, "cd" * 32


def usage(**changes):
    return {
        "api": "chat",
        "usage_status": "ok",
        "input_tokens": 100,
        "output_tokens": 20,
        "read_tokens": 20,
        "write_tokens": None,
        "write_1h_tokens": 0,
        "reasoning_tokens": 5,
        "tool_tokens": 0,
        **changes,
    }


def expected(amount, digest=FIRST):
    return {"target": "sample-chat", "request_id": digest, "expected_usd": amount}


def billed(amount, digest=FIRST):
    return {"request_id": digest, "amount_usd": amount}


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_missing_write_split_is_unknown_only_when_it_affects_price(api):
    rates = RATES | {"write": "3"}
    assert price(rates, usage(api=api))["cost_status"] == "unknown_split"
    assert price(rates, usage(api=api, write_tokens=0)) == price(RATES, usage(api=api))
    assert price(rates, usage(api=api, read_tokens=100))["cost_status"] == "ok"
    assert price(RATES | {"write": "2"}, usage(api=api))["cost_status"] == "ok"


@pytest.mark.parametrize(
    "bad",
    [
        True,
        0,
        0.1,
        None,
        {},
        "",
        "0.",
        " 0",
        "00.1",
        "1.1 ",
        "-0",
        "1e2",
        ".1",
        "NaN",
        "Infinity",
        "0.0000000000000000001",
        "１２",
        "0,05",
        "1" * 19,
    ],
)
def test_rates_are_unsigned_fixed_point_strings_only(bad):
    with pytest.raises(ValueError):
        validate_tariff(RATES | {"input": bad})


def test_tariff_schema_and_normalization():
    assert validate_tariff({"input": "10.000", "output": "0.0"}) == {"input": "10", "output": "0"}
    for spec in (None, {}, {"input": "1"}, {"output": "1"}, RATES | {"currency": "USD"}):
        with pytest.raises(ValueError):
            validate_tariff(spec)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_cached_prompt_and_reasoning_are_subsets(api):
    prompt, output = ("prompt", "completion") if api == "chat" else ("input", "output")
    block = {
        prompt + "_tokens": 100,
        output + "_tokens": 20,
        "total_tokens": 120,
        prompt + "_tokens_details": {"cached_tokens": 20},
        output + "_tokens_details": {"reasoning_tokens": 5},
    }
    counts = dict(normalize(api, {"usage": block}, 128), api=api)
    assert price(RATES, counts) == {"cost_status": "ok", "expected_usd": "0.00037"}
    assert price(RATES | {"reasoning": "4"}, counts)["expected_usd"] == "0.00034"


def test_claude_ttl_components_are_priced_once():
    reply = {
        "usage": {
            "input_tokens": 80,
            "output_tokens": 20,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 10,
            "cache_creation": {"ephemeral_5m_input_tokens": 7, "ephemeral_1h_input_tokens": 3},
        }
    }
    counts = dict(normalize("messages", reply, 128), api="messages")
    assert counts["input_tokens"] == 110
    assert price(RATES | {"write": "3"}, counts)["cost_status"] == "missing_rate"
    assert price(RATES | {"write_1h": "4"}, counts)["cost_status"] == "missing_rate"
    actual = price(RATES | {"write": "3", "write_1h": "4"}, counts)
    assert actual == {"cost_status": "ok", "expected_usd": "0.000403"}
    counts["write_1h_tokens"] = counts["write_tokens"]
    assert price(RATES | {"write_1h": "4"}, counts)["expected_usd"] == "0.00041"


def test_gemini_extra_tool_prompt_and_thoughts():
    reply = {
        "usageMetadata": {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 20,
            "candidatesTokenCount": 15,
            "thoughtsTokenCount": 5,
            "toolUsePromptTokenCount": 10,
            "totalTokenCount": 130,
        }
    }
    counts = dict(normalize("gemini", reply, 128), api="gemini")
    assert price(RATES, counts)["expected_usd"] == "0.00039"
    assert price(RATES | {"reasoning": "4", "tool": "3"}, counts)["expected_usd"] == "0.00037"


@pytest.mark.parametrize(
    "changes",
    [
        {"input_tokens": 0},
        {"output_tokens": -1},
        {"tool_tokens": True},
        {"read_tokens": 0.0},
        {"reasoning_tokens": 21},
        {"read_tokens": 101},
        {"read_tokens": 70, "write_tokens": 31},
        {"write_tokens": 5, "write_1h_tokens": 6},
        {"tool_tokens": 2**31 - 1},
        {"api": "unknown"},
    ],
)
def test_invalid_counts_never_produce_a_price(changes):
    assert price(RATES, usage(**changes)) == {"cost_status": "invalid_usage", "expected_usd": None}


def test_missing_details_are_not_assumed_free():
    flat = {"input": "2", "read": "2", "write": "2", "output": "10"}
    assert price(None, usage())["cost_status"] == "missing_rate"
    assert price(RATES, usage(usage_status="missing"))["cost_status"] == "missing_usage"
    assert price(RATES, usage(usage_status="invalid"))["cost_status"] == "invalid_usage"
    assert price(RATES, usage(read_tokens=None))["cost_status"] == "unknown_split"
    assert price(flat, usage(read_tokens=None))["expected_usd"] == "0.0004"
    assert (
        price(flat, usage(api="messages", read_tokens=None, write_tokens=0))["cost_status"]
        == "unknown_split"
    )
    assert price(flat, usage(api="messages", read_tokens=0))["cost_status"] == "unknown_split"
    assert price(flat, usage(api="messages", read_tokens=0, write_tokens=0))["expected_usd"] == "0.0004"
    assert price(RATES | {"reasoning": "1"}, usage(reasoning_tokens=None))["cost_status"] == "unknown_split"
    assert price(RATES | {"reasoning": "10"}, usage(reasoning_tokens=None))["expected_usd"] == "0.00037"
    assert price({"input": "2", "output": "10"}, usage())["cost_status"] == "missing_rate"


def test_exact_cost_for_a_single_token_and_extreme_totals():
    count = usage(input_tokens=1, output_tokens=1, read_tokens=0, reasoning_tokens=0)
    with localcontext() as context:
        context.prec = 3
        atom = price({"input": "0.000000000000000001", "output": "0"}, count)["expected_usd"]
        assert atom == "0." + "0" * 23 + "1"
        assert sum_usd([atom] * 1000) == "0." + "0" * 20 + "1"
        other = "999999999999999999.999999999999999999999999"
        assert sum_usd([other, atom]) == "1000000000000000000"
        result = reconcile([expected(other), expected(atom, SECOND)], [billed(other), billed("0", SECOND)])
        assert result["delta_usd"] == "-" + atom
        assert result["expected_usd"] == "1000000000000000000"
        assert result["status"] == "difference"


def test_never_infer_a_zero_from_no_data():
    assert sum_usd([]) is None
    assert sum_usd(["0.0", "0"]) == "0"
    empty = reconcile([], [])
    assert empty["status"] == "empty" and empty["matched"] == 0
    assert empty["expected_usd"] is empty["billed_usd"] is empty["delta_usd"] is None
    free = reconcile([expected("0")], [billed("0")])
    assert free["matched"] == 1 and free["expected_usd"] == free["billed_usd"] == free["delta_usd"] == "0"


def test_offsets_do_not_hide_per_request_differences():
    estimates = [expected("0.1"), expected("0.2", SECOND)]
    charges = [billed("0.195", SECOND), billed("0.105", FIRST.upper())]
    result = reconcile(estimates, charges)
    assert result["status"] == "difference" and result["matched"] == 2
    assert result["counts"] == {"over": 1, "under": 1}
    assert result["expected_usd"] == result["billed_usd"] == "0.3" and result["delta_usd"] == "0"
    assert [row["delta_usd"] for row in result["rows"]] == ["0.005", "-0.005"]
    assert json.loads(json.dumps(result)) == result
    assert reconcile(estimates, charges, tolerance_usd="0.005")["status"] == "match"
    assert reconcile(estimates, charges, tolerance_usd="0.00499")["status"] == "difference"


@pytest.mark.parametrize(
    ("left", "right", "issue"),
    [
        ([expected("1")], [], "missing_bill"),
        ([], [billed("1")], "unexpected_bill"),
        ([expected(None)], [billed("1")], "unpriced"),
        ([expected("1")] * 2, [billed("1")], "duplicate_expected"),
        ([expected("1")], [billed("1"), billed("2", FIRST.upper())], "duplicate_bill"),
        ([expected("1")] * 2, [billed("1")] * 2, "duplicate_both"),
    ],
)
def test_ambiguous_or_incomplete_rows_are_excluded(left, right, issue):
    result = reconcile(left, right)
    assert result["status"] == "incomplete" and result["counts"] == {issue: 1}
    assert result["matched"] == 0 and result["delta_usd"] is result["rows"][0]["delta_usd"] is None
    mixed = reconcile(left + [expected("3", SECOND)], right + [billed("4", SECOND)])
    assert mixed["matched"] == 1 and mixed["counts"] == {issue: 1, "over": 1}
    assert (mixed["expected_usd"], mixed["billed_usd"], mixed["delta_usd"]) == ("3", "4", "1")


def test_reject_unsafe_join_fields_and_unsupported_statement_values():
    for bad in (None, -1, 0.002, "-1", "1e3", "0." + "1" * 25):
        with pytest.raises(ValueError):
            reconcile([], [billed(bad)])
        with pytest.raises(ValueError):
            reconcile([], [], tolerance_usd=bad)
    for bad in ("not-a-digest", "a" * 63, "g" * 64, None):
        with pytest.raises(ValueError):
            reconcile([], [billed("1", bad)])
    with pytest.raises(ValueError):
        reconcile([expected("1") | {"target": "sk-sensitive"}], [])
    with pytest.raises(ValueError):
        reconcile([], [billed("1") | {"currency": "EUR"}])
