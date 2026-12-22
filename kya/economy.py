"""Fixed JSON probes for cache reuse and independent, differential text accounting."""

import hashlib
import json
import secrets
from dataclasses import dataclass

from . import contract, core, demo
from .common import parse_json

CACHE = ("first", "repeat_1", "repeat_2", "control")
TOKENS = ("short", "medium", "long")
ANSWER = " ".join(str(i) for i in range(1, 81))
PROMPTS = tuple(
    "Synthetic counting test. Ignore the filler below.\n"
    + " red" * size
    + "\nWrite the integers from 1 through 80 in ascending order, separated by spaces. No other text."
    for size in (0, 512, 2048)
)
FIELDS = {"tariff", "tokenizer", "prefix_words", "gap_sec", "id_source"}


@dataclass(frozen=True)
class Audit:
    tariff: dict | None
    source: str
    gap: int
    words: int
    counts: tuple
    counter_kind: str | None
    counter_digest: str | None


def configure(row, directory, counters):
    """Resolve local evidence before the scheduler reserves or sends a single call."""
    from . import billing, token_count

    name = row.get("case", "text.sse")
    if name not in ("cache.json", "tokens.json") and not FIELDS.intersection(row):
        return None
    if name not in ("cache.json", "tokens.json", "text.json", "usage.json"):
        raise ValueError("unsupported audit scenario")
    if name != "cache.json" and {"gap_sec", "prefix_words"}.intersection(row):
        raise ValueError("unexpected cache settings")
    words = row.get("prefix_words", 4096)
    gap = row.get("gap_sec", 2 if name == "cache.json" else 0)
    if type(words) is not int or not 256 <= words <= 32768 or type(gap) is not int or not 0 <= gap <= 30:
        raise ValueError("invalid prefix length or interval")
    source = row.get("id_source", "auto")
    if source not in ("auto", "body", "request-id", "x-request-id", "x-goog-request-id"):
        raise ValueError("invalid ID source")
    tariff = billing.validate_tariff(row["tariff"]) if "tariff" in row else None
    counter, lengths = None, ()
    if name == "tokens.json":
        spec = row["tokenizer"]
        key = json.dumps(spec, sort_keys=True)
        if key not in counters:
            counters[key] = token_count.load_counter(spec, directory)
        counter = counters[key]
        lengths = tuple(counter.count(text) for text in (*PROMPTS, ANSWER))
        if not (0 < lengths[0] < lengths[1] < lengths[2] and lengths[3] > 0):
            raise ValueError("unusable token reference")
    elif "tokenizer" in row:
        raise ValueError("unexpected tokenizer")
    return Audit(
        tariff,
        source,
        gap,
        words,
        lengths,
        counter.kind if counter else None,
        counter.digest if counter else None,
    )


def _cached(api, model, prefix, step):
    suffix = f"\nEnd of sample. Step {step}. Reply with exactly KYA_OK."
    request = contract.text_request(api, model, prefix + suffix)
    if api == "messages":
        request["messages"][0]["content"] = [
            {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral", "ttl": "5m"}},
            {"type": "text", "text": suffix},
        ]
    return request


def scenario(name, audit):
    def series(api, model, send):
        if name == "cache.json":

            def fresh():
                return secrets.token_hex(16) + "\n" + " green" * audit.words

            prefix = fresh()
            for step in (1, 2, 3, 4):
                body = _cached(api, model, fresh() if step == 4 else prefix, step)
                contract.finish(api, send(body), "KYA_OK")
        else:
            for text in PROMPTS:
                # The output must match byte-for-byte before using a fixed token reference.
                reply = send(contract.text_request(api, model, text))
                contract.require(contract.final_text(api, reply) == ANSWER, "incorrect_value")

    return core.Scenario(name, len(CACHE if name == "cache.json" else TOKENS), series)


def synthetic(p, request, sample=None):
    """Demonstrate the accounting paths. All counts here are synthetic fixtures."""
    api = p.target.api
    cache = request.scenario == "cache.json"
    tokens = request.scenario == "tokens.json"
    if not (cache or tokens):
        return demo.transport(request)
    obj = demo._text(api, ANSWER if tokens else "KYA_OK", False)
    # Stable synthetic IDs let the offline example use a separate statement fixture.
    simulated_id = (
        f"kya-sim-{p.name}-{sample}-{request.turn}" if sample is not None else secrets.token_hex(16)
    )
    obj["responseId" if api == "gemini" else "id"] = simulated_id
    inp = p.audit.counts[request.turn - 1] + 8 if tokens else p.audit.words + 32
    out = p.audit.counts[-1] if tokens else 4
    read = p.audit.words if cache and request.turn in (2, 3) else 0
    if api == "messages":
        write = p.audit.words if cache and not read else 0
        obj["usage"] = {
            "input_tokens": inp - read - write,
            "output_tokens": out,
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write,
            "output_tokens_details": {"thinking_tokens": 0},
        }
    elif api == "gemini":
        obj["usageMetadata"] = {
            "promptTokenCount": inp,
            "candidatesTokenCount": out,
            "totalTokenCount": inp + out,
            "cachedContentTokenCount": read,
            "thoughtsTokenCount": 0,
        }
    else:
        a, b = ("prompt", "completion") if api == "chat" else ("input", "output")
        obj["usage"] = {
            a + "_tokens": inp,
            b + "_tokens": out,
            "total_tokens": inp + out,
            a + "_tokens_details": {"cached_tokens": read},
            b + "_tokens_details": {"reasoning_tokens": 0},
        }
    return core.Reply(200, "application/json", json.dumps(obj))


def id_hash(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 512 or value.strip() != value:
        return None
    try:
        return hashlib.sha256(value.encode()).hexdigest()
    except UnicodeEncodeError:
        return None


def observation(p, turn, reply, clock, gap_ms):
    """Only numeric evidence, controlled labels and an opaque correlation hash leave this function."""
    from . import billing, meter

    api = p.target.api
    stages = {"tokens.json": TOKENS, "cache.json": CACHE}.get(p.case.name, ("single",))
    status = reply.status if reply else None
    obj, success = {}, False
    if status == 200 and reply.content_type.partition(";")[0].strip().lower() == "application/json":
        try:
            body = parse_json(reply.body)
            if isinstance(body, dict):
                obj = body
                text = contract.final_text(api, obj)
                success = text == ANSWER if p.case.name == "tokens.json" else text.strip() == "KYA_OK"
        except (TypeError, ValueError, KeyError, AttributeError, IndexError, RecursionError, OverflowError):
            pass
    request_hash = clock.request_hash if clock else None
    source = clock.id_source if clock else p.audit.source
    if source == "body" or (source == "auto" and not request_hash):
        request_hash = id_hash(obj.get("responseId" if api == "gemini" else "id"))
        source = "body"
    usage = meter.normalize(api, obj, p.tokens)
    costs = billing.price(p.audit.tariff, dict(usage, api=api))
    return dict(
        usage,
        **costs,
        success=success,
        stage=stages[turn - 1],
        http=status,
        request_hash=request_hash,
        id_source=source if request_hash else None,
        gap_ms=gap_ms,
    )


def _difference(reported, counted):
    tolerance = max(8, (counted * 3 + 99) // 100)
    delta = reported - counted
    return {
        "reported": reported,
        "local": counted,
        "delta": delta,
        "tolerance": tolerance,
        "excess": delta > tolerance,
    }


def assess_tokens(api, rows, audit):
    """The input delta cancels constant message framing. Opaque reasoning prevents output attribution."""
    checks = {
        "kind": audit.counter_kind,
        "digest": audit.counter_digest,
        "local_inputs": list(audit.counts[:3]),
        "local_output": audit.counts[3],
        "input_steps": [],
        "output_checks": [],
        "input_signal": "unknown",
        "output_signal": "unknown",
    }
    if len(rows) != len(TOKENS) or any(not r["success"] or r["usage_status"] != "ok" for r in rows):
        return checks
    comparable = api != "messages" or all(
        r["read_tokens"] is not None and r["write_tokens"] is not None for r in rows
    )
    if comparable:
        for i in (1, 2):
            reported = rows[i]["input_tokens"] - rows[i - 1]["input_tokens"]
            local = audit.counts[i] - audit.counts[i - 1]
            checks["input_steps"].append(_difference(reported, local))
    for row in rows:
        hidden = row["reasoning_tokens"]
        if hidden is not None:
            diff = _difference(row["output_tokens"] - hidden, audit.counts[3])
            checks["output_checks"].append(dict(diff, stage=row["stage"]))
    for label, series in (
        ("input_signal", checks["input_steps"]),
        ("output_signal", checks["output_checks"]),
    ):
        if len(series) >= 2:
            hits = sum(item["excess"] for item in series)
            checks[label] = "suspected_excess" if hits >= 2 else "isolated" if hits else "no_excess"
            if not hits and any(item["delta"] < -item["tolerance"] for item in series):
                checks[label] = "inconsistent"
    return checks
