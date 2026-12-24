"""Local pricing evidence and exact one-to-one matching of provider statement rows."""

import json
from collections import Counter

from . import baseline, billing, economy, meter
from .common import parse_json

_SCHEMA = (
    """CREATE TABLE economics(
        sample INTEGER PRIMARY KEY REFERENCES samples(id),
        signal TEXT NOT NULL, payload TEXT NOT NULL
    )""",
    "ALTER TABLE targets ADD COLUMN audit_state TEXT DEFAULT 'unknown'",
    "ALTER TABLE targets ADD COLUMN audited INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE daily ADD COLUMN extra INTEGER NOT NULL DEFAULT 0",
    "CREATE TABLE request_ids(sample INTEGER REFERENCES economics(sample), digest TEXT NOT NULL)",
    "CREATE INDEX request_lookup ON request_ids(digest,sample)",
)


def install(db, mode):
    stored, version = db.execute("SELECT mode,version FROM kya_monitor").fetchone()
    if stored != mode or version not in (1, 2):
        raise ValueError("incompatible database")
    if version == 1:
        for sql in _SCHEMA:
            db.execute(sql)
        db.execute("UPDATE kya_monitor SET version=2")


def _cache_signal(rows):
    if len(rows) != len(economy.CACHE) or any(
        not r["success"] or r["usage_status"] != "ok" or r["read_tokens"] is None for r in rows
    ):
        return "unknown"
    if rows[0]["read_tokens"] or rows[-1]["read_tokens"]:
        return "control_hit"
    hits = sum(r["read_tokens"] > 0 for r in rows[1:3])
    return ("no_reuse", "partial", "reuse")[hits]


def _totals(rows):
    priced = [r["expected_usd"] for r in rows if r["cost_status"] == "ok"]
    return {
        "attempts": len(rows),
        "priced": len(priced),
        "expected_usd": billing.sum_usd(priced),
        "cost_statuses": dict(Counter(r["cost_status"] for r in rows)),
        "without_id": sum(not r["request_hash"] for r in rows),
    }


def series(p, rows):
    data = {"rows": rows, "tariff": p.audit.tariff, **_totals(rows)}
    if p.target.api in ("chat", "responses"):
        data["cache_write_accounting"] = True
    data["reserve_overrun_micros"] = sum(
        billing.extra_micros(r["expected_usd"], p.reserve) for r in rows if r["expected_usd"] is not None
    )
    good = [r for r in rows if r["success"]]
    data["complete_usage"] = len(good) == p.case.calls and all(r["usage_status"] == "ok" for r in good)
    signal = "clear"
    if any(r["usage_status"] == "invalid" for r in good):
        signal = "invalid_usage"
    elif not data["complete_usage"]:
        signal = "unknown"
    if p.case.name in economy.CACHE_CASES:
        if p.audit.explicit_cache:
            data["explicit_cache"] = True
        state = data["cache_status"] = _cache_signal(rows)
        if signal == "clear":
            signal = {"reuse": "clear", "no_reuse": "no_reuse"}.get(state, "unknown")
    if p.case.name in economy.TOKEN_CASES:
        checks = data["counts"] = economy.assess_tokens(p.target.api, rows, p.audit)
        signals = (checks["input_signal"], checks["output_signal"])
        if "suspected_excess" in signals:
            signal = "usage_excess"
        elif signal == "clear" and signals != ("no_excess", "no_excess"):
            signal = "unknown"
    data["signal"] = signal
    return data


_EXCESS = {"excess_input": {"input"}, "excess_output": {"output"}, "usage_excess": {"input", "output"}}


def _transition(previous, prior, audit):
    # Confirm each direction separately. A previously hidden output cannot clear an output alert.
    if "counts" in audit and "counts" in prior:
        active = set(_EXCESS.get(previous, set()))
        for side in ("input", "output"):
            field = side + "_signal"
            if prior["counts"][field] == audit["counts"][field]:
                if audit["counts"][field] == "suspected_excess":
                    active.add(side)
                elif audit["counts"][field] == "no_excess":
                    active.discard(side)
        if active:
            return next(code for code, directions in _EXCESS.items() if active == directions)
        if previous in _EXCESS:
            return "clear" if audit["signal"] == "clear" else "unknown"
    signal = audit["signal"]
    if prior["signal"] == signal and signal != "usage_excess":
        if previous == "invalid_usage" and prior["complete_usage"] and audit["complete_usage"]:
            return signal
        if signal == "unknown" and previous not in ("unknown", "clear"):
            return previous
        return signal
    return previous


def record(db, target, sid, recent, audit):
    """Keep pricing alerts separate from provider availability. Only corroborated events change state."""
    previous = target["audit_state"]
    if not audit:
        return previous
    signal = audit["signal"]
    db.execute(
        "INSERT INTO economics VALUES (?,?,?)",
        (sid, signal, json.dumps(audit, separators=(",", ":"), allow_nan=False)),
    )
    db.executemany(
        "INSERT INTO request_ids VALUES (?,?)",
        ((sid, r["request_hash"]) for r in audit["rows"] if r["request_hash"]),
    )
    if len(recent) >= 2:
        last = db.execute("SELECT payload FROM economics WHERE sample=?", (recent[-2]["id"],)).fetchone()
        if last:
            return _transition(previous, parse_json(last["payload"]), audit)
    return previous


def _cache(rows, api):
    result = meter.cache_summary(rows)
    if api == "messages" and (result["read_unknown"] or result["write_unknown"]):
        # A partial Claude input can understate both numerator and denominator.
        result.update(input_incomplete=True, read_share_pct=None)
    return result


def summary(db, target, since, now, tail):
    data = db.execute(
        """SELECT s.id,s.at,s.calls,s.reserve,e.payload FROM samples s LEFT JOIN economics e ON s.id=e.sample
           WHERE s.target=? AND s.at BETWEEN ? AND ? AND s.calls>0 ORDER BY s.id""",
        (target["target"], since, now),
    ).fetchall()
    runs = [dict(parse_json(r["payload"]), sample=r["id"], at=r["at"]) for r in data if r["payload"]]
    unknown = [r for r in data if not r["payload"]]
    rows = [r for run in runs for r in run["rows"]]
    good = [r for r in rows if r["success"]]
    result = {
        **_totals(rows),
        "state": target["audit_state"],
        "signals": dict(Counter(r["signal"] for r in runs)),
        "latest": runs[-1] if runs else None,
        "unconfirmed_runs": len(unknown),
        "unconfirmed_calls_max": sum(r["calls"] for r in unknown),
        "unconfirmed_reserve_micros": sum(r["reserve"] for r in unknown),
        "overrun_runs": sum(r["reserve_overrun_micros"] > 0 for r in runs),
        "cache": _cache(good, target["api"]),
    }
    if target["scenario"] in economy.CACHE_CASES:
        result["cache_statuses"] = dict(Counter(r["cache_status"] for r in runs))
        for key, phases in (
            ("initial", ("first",)),
            ("warm", ("repeat_1", "repeat_2")),
            ("control", ("control",)),
        ):
            result[key] = _cache([r for r in good if r["stage"] in phases], target["api"])
    if tail:
        result["recent"] = runs[-tail:]
    return result


def _statement_rows(rows):
    if not isinstance(rows, list):
        raise TypeError("invalid statement")
    items = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("invalid record")
        if row.keys() == {"request_id", "amount_usd"}:
            digest = economy.id_hash(row["request_id"])
        elif row.keys() == {"request_hash", "amount_usd"}:
            digest = row["request_hash"]
        else:
            raise ValueError("invalid statement fields")
        items.append({"request_id": digest, "amount_usd": row["amount_usd"]})
    return items


def reconcile(db, document, tolerance):
    """Scope to one target and the specified inclusive range of local sample IDs."""
    fields = {"mode", "target", "first_sample", "last_sample", "rows"}
    if not isinstance(document, dict) or document.keys() != fields:
        raise ValueError("invalid statement")
    mode, version = db.execute("SELECT * FROM kya_monitor").fetchone()
    name = document["target"]
    lo, hi = document["first_sample"], document["last_sample"]
    if not (
        mode == document["mode"]
        and version == 2
        and baseline.valid_tag(name)
        and type(lo) is type(hi) is int
        and 0 < lo <= hi
    ):
        raise ValueError("wrong statement scope")
    records = db.execute(
        """SELECT s.id,s.calls,s.outcome,e.payload FROM samples s LEFT JOIN economics e ON s.id=e.sample
        WHERE s.target=? AND s.id BETWEEN ? AND ? ORDER BY s.id""",
        (name, lo, hi),
    ).fetchall()
    if not records or records[0]["id"] != lo or records[-1]["id"] != hi:
        raise ValueError("unknown sample range")
    expected = []
    signals = Counter()
    unlinked = 0
    for sample in records:
        if not sample["payload"]:
            unlinked += sample["calls"]
            continue
        details = parse_json(sample["payload"])
        signals[details["signal"]] += 1
        rows = details["rows"]
        if len(rows) != sample["calls"]:
            raise ValueError("partial ledger")
        for r in rows:
            if not r["request_hash"]:
                unlinked += 1
            else:
                expected.append(
                    {"request_id": r["request_hash"], "target": name, "expected_usd": r["expected_usd"]}
                )
    ambiguous = {
        r[0]
        for r in db.execute(
            """SELECT DISTINCT i.digest FROM request_ids i JOIN samples s ON i.sample=s.id
        WHERE s.target=? AND i.sample BETWEEN ? AND ? AND EXISTS (
          SELECT 1 FROM request_ids other JOIN samples os ON os.id=other.sample
          WHERE other.digest=i.digest AND os.target=s.target AND other.sample<>i.sample
        )""",
            (name, lo, hi),
        )
    }
    result = billing.reconcile(
        expected, _statement_rows(document["rows"]), tolerance_usd=tolerance, ambiguous=ambiguous
    )
    result.update(basis="reported_usage", usage_signals=dict(signals))
    if unlinked:
        result["status"] = "incomplete"
    for r in result["rows"]:
        r["request_hash"] = r.pop("request_id")
    return dict(result, mode=mode, target=name, first_sample=lo, last_sample=hi, unlinked=unlinked)
