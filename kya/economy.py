"""Synthetic probes for cache reuse and independent, differential text accounting."""

import hashlib
import json
import re
import secrets
from dataclasses import dataclass

from . import contract, core, demo
from .common import parse_json
from .textstream import CHAT_REASONING_FIELDS

CACHE = ("first", "repeat_1", "repeat_2", "control")
TOKENS = ("short", "medium", "long")
ANSWER = " ".join(str(i) for i in range(1, 81))
PROMPTS = tuple(
    "Synthetic counting test. Ignore the filler below.\n"
    + " red" * size
    + "\nWrite the integers from 1 through 80 in ascending order, separated by spaces. No other text."
    for size in (0, 512, 2048)
)
FIELDS = {"tariff", "tokenizer", "prefix_words", "gap_sec", "id_source", "explicit_cache"}
CACHE_CASES = {"cache.json", "cache.sse"}
TOKEN_CASES = {"tokens.json", "tokens.sse"}
SERIES = CACHE_CASES | TOKEN_CASES


@dataclass(frozen=True)
class Audit:
    tariff: dict | None
    source: str
    gap: int
    words: int
    counts: tuple
    counter_kind: str | None
    counter_digest: str | None
    explicit_cache: bool = False


def configure(row, directory, counters):
    """Resolve local evidence before the scheduler reserves or sends a single call."""
    from . import billing, token_count

    name = row.get("case", "text.sse")
    if name not in SERIES and not FIELDS.intersection(row):
        return None
    if name not in SERIES and name not in ("text.json", "usage.json", "text.sse", "speed.sse"):
        raise ValueError("unsupported audit scenario")
    if name not in CACHE_CASES and {"gap_sec", "prefix_words", "explicit_cache"}.intersection(row):
        raise ValueError("unexpected cache settings")
    explicit = row.get("explicit_cache", False)
    if type(explicit) is not bool or (explicit and row["api"] != "responses"):
        raise ValueError("explicit_cache requires a Responses cache probe")
    words = row.get("prefix_words", 4096)
    gap = row.get("gap_sec", 2 if name in CACHE_CASES else 0)
    if type(words) is not int or not 256 <= words <= 32768 or type(gap) is not int or not 0 <= gap <= 30:
        raise ValueError("invalid prefix length or interval")
    source = row.get("id_source", "auto")
    if source not in ("auto", "body", "request-id", "x-request-id", "x-goog-request-id"):
        raise ValueError("invalid ID source")
    tariff = billing.validate_tariff(row["tariff"]) if "tariff" in row else None
    counter, lengths = None, ()
    if name in TOKEN_CASES:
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
        explicit,
    )


def developer_prefix(api, model):
    """Keep a stable message boundary before the varying tail on newer GPT models."""
    gpt = re.match(r"gpt-(\d+)(?:[.-]|$)", model.rsplit("/", 1)[-1], re.IGNORECASE)
    return api in ("chat", "responses") and gpt is not None and int(gpt[1]) >= 5


def _cached(api, model, prefix, step, *, explicit=False):
    suffix = f"\nEnd of sample. Step {step}. Reply with exactly KYA_OK."
    if explicit or developer_prefix(api, model):
        request = contract.text_request(api, model, suffix)
        messages = request["input" if api == "responses" else "messages"]
        content = prefix
        if explicit:
            request["prompt_cache_options"] = {"mode": "explicit"}
            content = [
                {"type": "input_text", "text": prefix, "prompt_cache_breakpoint": {"mode": "explicit"}}
            ]
        messages.insert(0, {"role": "developer", "content": content})
        return request
    request = contract.text_request(api, model, prefix + suffix)
    if api == "messages":
        request["messages"][0]["content"] = [
            {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral", "ttl": "5m"}},
            {"type": "text", "text": suffix},
        ]
    return request


def scenario(name, audit):
    def series(api, model, send):
        if name in CACHE_CASES:

            def fresh():
                return secrets.token_hex(16) + "\n" + " green" * audit.words

            prefix = fresh()
            for step in (1, 2, 3, 4):
                body = _cached(
                    api, model, fresh() if step == 4 else prefix, step, explicit=audit.explicit_cache
                )
                contract.finish(api, contract.decode(api, send(body), tool=False), "KYA_OK")
        else:
            for text in PROMPTS:
                # The output must match byte-for-byte before using a fixed token reference.
                reply = contract.decode(api, send(contract.text_request(api, model, text)), tool=False)
                contract.require(contract.final_text(api, reply) == ANSWER, "incorrect_value")

    return core.Scenario(
        name, len(CACHE if name in CACHE_CASES else TOKENS), series, stream=name.endswith(".sse")
    )


def synthetic(p, request, sample=None):
    """Demonstrate the accounting paths. All counts here are synthetic fixtures."""
    api = p.target.api
    cache = request.scenario in CACHE_CASES
    tokens = request.scenario in TOKEN_CASES
    if not (cache or tokens or p.case.stream):
        return demo.transport(request)
    speed = request.scenario == "speed.sse"
    text = ANSWER if tokens or speed else "KYA_OK"
    obj = demo._text(api, text, False)
    # Stable synthetic IDs let the offline example use a separate statement fixture.
    simulated_id = (
        f"kya-sim-{p.name}-{sample}-{request.turn}" if sample is not None else secrets.token_hex(16)
    )
    obj["responseId" if api == "gemini" else "id"] = simulated_id
    inp = p.audit.counts[request.turn - 1] + 8 if tokens else (p.audit.words if cache else 0) + 32
    out = p.audit.counts[-1] if tokens else (159 if speed else 4)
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
            a + "_tokens_details": {"cached_tokens": read, "cache_write_tokens": 0},
            b + "_tokens_details": {"reasoning_tokens": 0},
        }
    if p.case.stream:
        usage = obj["usageMetadata" if api == "gemini" else "usage"]
        if api == "chat" and not p.include_usage:
            usage = None
        raw = demo._text(api, text, True, usage=usage, response_id=simulated_id)["sse"]
        return core.Reply(200, "text/event-stream", raw)
    return core.Reply(200, "application/json", json.dumps(obj))


def id_hash(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 512 or value.strip() != value:
        return None
    try:
        return hashlib.sha256(value.encode()).hexdigest()
    except UnicodeEncodeError:
        return None


def _read_stream(p, raw):
    from .stream import litellm_stream
    from .stream_usage import extract

    api = p.target.api
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if p.target.stream_profile == "litellm":
        raw, _ = litellm_stream(api, raw)
    # Do not price a trailer from a truncated, failed or otherwise invalid stream.
    decoded = contract.decode(api, {"content_type": "text/event-stream", "sse": raw}, tool=False)
    return extract(api, raw), decoded


def observation(p, turn, reply, clock, gap_ms):
    """Only numeric evidence, controlled labels and an opaque correlation hash leave this function."""
    from . import billing, meter

    api = p.target.api
    name = p.case.name
    stages = TOKENS if name in TOKEN_CASES else CACHE if name in CACHE_CASES else ("single",)
    status = reply.status if reply else None
    obj, success, reasoning_seen = {}, False, False
    if status == 200:
        try:
            mime = reply.content_type.partition(";")[0].strip().lower()
            if p.case.stream and mime == "text/event-stream":
                obj, decoded = _read_stream(p, reply.body)
            elif not p.case.stream and mime == "application/json":
                raw = reply.body.decode("utf-8") if isinstance(reply.body, bytes) else reply.body
                obj = parse_json(raw)
                if not isinstance(obj, dict) or "sse" in obj:
                    obj = {}
                decoded = obj
            else:
                raise ValueError("unexpected response type")
            text = contract.final_text(api, decoded)
            if api == "chat":
                message = decoded["choices"][0]["message"]
                reasoning_seen = bool(decoded.get("_has_reasoning_fields")) or any(
                    message.get(k) for k in CHAT_REASONING_FIELDS
                )
            elif api == "messages":
                reasoning_seen = any(
                    b["type"] in ("thinking", "redacted_thinking") for b in decoded["content"]
                )
            elif api == "responses":
                reasoning_seen = any(
                    item["type"] == "reasoning" and item.get("summary") for item in decoded["output"]
                )
            elif api == "gemini":
                reasoning_seen = any(
                    part.get("thought") for part in decoded["candidates"][0]["content"]["parts"]
                )
            if name == "speed.sse":
                success = text.split() == ANSWER.split()
            else:
                success = text == ANSWER if name in TOKEN_CASES else text.strip() == "KYA_OK"
        except (TypeError, ValueError, KeyError, AttributeError, IndexError, RecursionError, OverflowError):
            pass
    request_hash = clock.request_hash if clock else None
    source = clock.id_source if clock else p.audit.source
    if source == "body" or (source == "auto" and not request_hash):
        request_hash = id_hash(obj.get("responseId" if api == "gemini" else "id"))
        source = "body"
    usage = meter.normalize(api, obj, p.tokens, reasoning_seen=reasoning_seen)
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
        **({"phases": clock.phases()} if clock else {}),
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
