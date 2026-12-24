"""Reprice reported usage and compare individual requests with a supplied USD statement."""

import re
from collections import Counter, defaultdict

from .baseline import valid_tag

_REQUIRED = {"input", "output"}
_RATES = _REQUIRED | {"read", "write", "write_1h", "reasoning", "tool"}
_MAX_TOKENS = 2**31 - 1
# Rates allow 18 decimal places per million. One token is exact at 24 places in USD.
_RATE_DIGITS = 18
_USD_DIGITS = _RATE_DIGITS + 6


def _units(value, places=_USD_DIGITS):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0|[1-9][0-9]{0,23})(?:\.[0-9]{1,24})?", value):
        raise ValueError("invalid decimal amount")
    whole, _, fraction = value.partition(".")
    if len(fraction) > places or len(whole) > places:
        raise ValueError("amount exceeds precision")
    return int(whole + fraction.ljust(places, "0"))


def _format(units, places=_USD_DIGITS):
    if units is None:
        return None
    sign = "-" if units < 0 else ""
    whole, fraction = divmod(abs(units), 10**places)
    return f"{sign}{whole}.{fraction:0{places}d}".rstrip("0").rstrip(".")


def sum_usd(amounts):
    """Keep unknown totals distinct from a legitimate zero, without per-row rounding."""
    total = None
    for amount in amounts:
        total = (total or 0) + _units(amount)
    return _format(total)


def extra_micros(amount, reserve):
    """Reserve at least the known price, rounding an excess up to the nearest microdollar."""
    quantum = 10 ** (_USD_DIGITS - 6)
    return max(0, (_units(amount) + quantum - 1) // quantum - reserve)


def _rates(spec):
    if not isinstance(spec, dict) or not _REQUIRED <= spec.keys() <= _RATES:
        raise ValueError("invalid tariff fields")
    return {k: _units(v, _RATE_DIGITS) for k, v in spec.items()}


def validate_tariff(spec):
    """Return canonical string rates per million tokens, with no silent currency conversion."""
    return {k: _format(v, _RATE_DIGITS) for k, v in _rates(spec).items()}


def _unknown(code):
    return {"cost_status": code, "expected_usd": None}


def price(tariff, usage):
    """Price a normalized observation. No provider billing data is inferred here."""
    if not isinstance(usage, dict) or usage.get("usage_status") != "ok":
        if isinstance(usage, dict) and usage.get("usage_status") == "missing":
            return _unknown("missing_usage")
        return _unknown("invalid_usage")
    if tariff is None:
        return _unknown("missing_rate")
    rates = _rates(tariff)
    api = usage.get("api")
    incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    read, write = usage.get("read_tokens"), usage.get("write_tokens")
    hour = usage.get("write_1h_tokens", 0)
    reasoning, tool = usage.get("reasoning_tokens"), usage.get("tool_tokens")
    if (
        api not in ("chat", "responses", "messages", "gemini")
        or any(type(n) is not int or n <= 0 for n in (incoming, outgoing))
        or any(type(n) is not int or n < 0 for n in (hour, tool))
        or any(n is not None and (type(n) is not int or n < 0) for n in (read, write, reasoning))
        or incoming + outgoing + tool > _MAX_TOKENS
        or (read or 0) + (write or 0) > incoming
        or hour > (write or 0)
        or (reasoning or 0) > outgoing
    ):
        return _unknown("invalid_usage")
    # Claude reports uncached input separately. Missing cache counts can change the total.
    # Compatible OpenAI APIs may split reads and writes out of the same input total.
    # A reported write requires an explicit rate, even if it equals the input rate.
    if (
        (api == "messages" and (read is None or write is None))
        or (
            api in ("chat", "responses")
            and write is None
            and read != incoming
            and rates.get("write", rates["input"]) != rates["input"]
        )
        or (read is None and rates.get("read") != rates["input"])
        or (reasoning is None and rates.get("reasoning", rates["output"]) != rates["output"])
    ):
        return _unknown("unknown_split")
    read, write, reasoning = read or 0, write or 0, reasoning or 0
    rates.setdefault("reasoning", rates["output"])
    rates.setdefault("tool", rates["input"])
    tokens = {
        "input": incoming - read - write,
        "read": read,
        "write": write - hour,
        "write_1h": hour,
        "output": outgoing - reasoning,
        "reasoning": reasoning,
        "tool": tool,
    }
    if any(n and k not in rates for k, n in tokens.items()):
        return _unknown("missing_rate")
    total = sum(n * rates[k] for k, n in tokens.items() if n)
    return {"cost_status": "ok", "expected_usd": _format(total)}


def _index(rows, *, expected):
    fields = {"request_id", "target", "expected_usd"} if expected else {"request_id", "amount_usd"}
    if not isinstance(rows, list):
        raise TypeError("invalid billing records")
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError("invalid billing fields")
        rid, target = row["request_id"], row.get("target")
        if not isinstance(rid, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", rid):
            raise ValueError("invalid request digest")
        if expected and not valid_tag(target):
            raise ValueError("invalid billing target")
        value = row["expected_usd" if expected else "amount_usd"]
        amount = None if expected and value is None else _units(value)
        groups[rid.lower()].append((target, amount))
    return groups


def reconcile(expected, billed, *, tolerance_usd="0", ambiguous=()):
    """Match only one-to-one digests. A positive delta means billed exceeds the estimate."""
    tolerance = _units(tolerance_usd)
    estimates, charges = _index(expected, expected=True), _index(billed, expected=False)
    total_estimate = total_charge = matched = 0
    rows = []
    counts = Counter()
    for rid in sorted(estimates.keys() | charges.keys()):
        left, right = estimates[rid], charges[rid]
        target, estimate = left[0] if len(left) == 1 else (None, None)
        charge = right[0][1] if len(right) == 1 else None
        delta = None
        if len(left) > 1 or (left and rid in ambiguous):
            estimate = None
            status = "duplicate_both" if len(right) > 1 else "duplicate_expected"
        elif len(right) > 1:
            status = "duplicate_bill"
        elif not left:
            status = "unexpected_bill"
        elif not right:
            status = "missing_bill"
        elif estimate is None:
            status = "unpriced"
        else:
            matched += 1
            total_estimate += estimate
            total_charge += charge
            delta = charge - estimate
            status = "match" if abs(delta) <= tolerance else ("over" if delta > 0 else "under")
        counts[status] += 1
        rows.append(
            {
                "request_id": rid,
                "target": target,
                "status": status,
                "expected_usd": _format(estimate),
                "billed_usd": _format(charge),
                "delta_usd": _format(delta),
            }
        )
    if not rows:
        status = "empty"
    elif matched < len(rows):
        status = "incomplete"
    else:
        status = "difference" if counts["over"] or counts["under"] else "match"
    return {
        "status": status,
        "expected_count": len(expected),
        "billed_count": len(billed),
        "matched": matched,
        "counts": dict(counts),
        "expected_usd": _format(total_estimate) if matched else None,
        "billed_usd": _format(total_charge) if matched else None,
        "delta_usd": _format(total_charge - total_estimate) if matched else None,
        "tolerance_usd": _format(tolerance),
        "rows": rows,
    }
