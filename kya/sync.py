"""Create a review-only catalog from a bounded public snapshot. No inference or API keys."""

import hashlib
import http.client
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import catalog, matrix_report, model_import
from .common import parse_json

_HOST = "raw.githubusercontent.com"
_PATH = "/BerriAI/litellm/main/model_prices_and_context_window.json"
_MAX = 16 * 1024 * 1024


def register(sub):
    p = sub.add_parser("sync", allow_abbrev=False, help="Собрать черновик каталога и отчёт об изменениях")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--litellm", type=Path, help="Локальный снимок LiteLLM")
    source.add_argument(
        "--fetch", action="store_true", help="Скачать публичный справочник LiteLLM с GitHub"
    )
    p.add_argument("--as-of", help="Дата локального снимка ГГГГ-ММ-ДД")
    p.add_argument("--catalog", type=Path, help="Базовый каталог, по умолчанию встроенный")
    p.add_argument("--out", type=Path, required=True, help="Новый файл черновика")
    p.add_argument("--json", action="store_true", help="Напечатать отчёт в JSON")


def _fetch():
    conn = http.client.HTTPSConnection(_HOST, timeout=30)
    try:
        conn.request("GET", _PATH)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Unexpected HTTP status")
        return response.read(_MAX + 1)
    finally:
        conn.close()


def review(base, raw, *, as_of=None):
    """Report differences, keeping all existing rows and annotations intact."""
    if len(raw) > _MAX:
        raise ValueError("Snapshot too large")
    rows, day, rejected = model_import.project(parse_json(raw), as_of=as_of)
    if not rows or any(e.as_of > day and e.source == "litellm" for e in base.entries):
        raise ValueError("Empty or stale snapshot")

    pairs = {(e.id, e.api): e for e in base.entries}
    added = [row for row in rows if (row["id"], row["api"]) not in pairs]
    candidate = catalog.update(base, added) if added else base
    if len(candidate.export().encode()) > 4 * 1024 * 1024:
        raise ValueError("Draft too large")

    # A missing flag can be a regression in a prior LiteLLM snapshot, but
    # it is not evidence against a capability from a different source.
    changes = {"added": [], "changed": [], "missing": []}
    for item in matrix_report.diff(base.document(), {"models": rows}):
        pair = {"id": item["id"], "api": item["api"]}
        existing = pairs.get((item["id"], item["api"]))
        if item["kind"] == "removed":
            if existing.chat_policy != "gateway_only" and model_import.native_pair(item["id"], item["api"]):
                changes["missing"].append(pair)
            continue
        fields = item["fields"]
        # Native snapshots cannot describe our per-request controls. A new
        # native endpoint for a gateway-only pair is worth reporting, though.
        if existing and existing.chat_policy != "gateway_only":
            fields.pop("chat_policy", None)
        for key in ("as_of", "source"):
            fields.pop(key, None)
        if existing and existing.source != "litellm":
            fields = {k: v for k, v in fields.items() if v["after"] not in ("unknown", "none")}
        if fields:
            changes[item["kind"]].append({**pair, "fields": fields})

    # Ignore fetch dates, prices and unrelated provider metadata when deduplicating alerts.
    digest = hashlib.sha256(json.dumps(changes, sort_keys=True).encode()).hexdigest()
    return candidate, {
        "format": "kya.sync/1",
        "as_of": day,
        "catalog_before": base.revision,
        "catalog_after": candidate.revision,
        "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
        "changes_sha256": digest,
        **changes,
        "rejected": rejected,
    }


def main(args):
    try:
        if args.out.exists():
            raise FileExistsError
        base = catalog.load_catalog(args.catalog)
        if args.fetch:
            if args.as_of is not None:
                raise ValueError("Remote snapshots use the UTC download date")
            raw = _fetch()
            day = datetime.now(timezone.utc).date().isoformat()
        else:
            with args.litellm.open("rb") as source:
                raw = source.read(_MAX + 1)
            day = args.as_of
        candidate, report = review(base, raw, as_of=day)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            out.write(candidate.export())
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"Новых пар модели и API в черновике {len(report['added'])}. "
                f"Расхождений с планом {len(report['changed'])}. "
                f"Нет в выборке {len(report['missing'])}. "
                f"Отклонено записей {sum(report['rejected'].values())}. "
                "Действующая матрица сохранена. Проверьте черновик через matrix --diff."
            )
    except FileExistsError:
        print("Файл уже есть. Укажите другой путь.", file=sys.stderr)
        return 2
    except (ValueError, RecursionError, OSError, http.client.HTTPException):
        print("Проверьте доступ к снимку, его дату и формат, каталог и путь черновика.", file=sys.stderr)
        return 2
    return 0
