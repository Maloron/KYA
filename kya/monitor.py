"""Opt-in synthetic probes. Planning, simulation and history never use the network."""

import http.client
import json
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path

from . import core, demo, economy, economy_report, live, notify
from .monitor_config import SPEED_TEXT, check, parse
from .monitor_store import Ledger, connect
from .timing import Timing


def register(sub):
    p = sub.add_parser("monitor", allow_abbrev=False, help="План или мониторинг по расписанию")
    p.add_argument("--config", type=Path, required=True, help="JSON со списком проверок без ключей")
    p.add_argument("--db", type=Path, help="Файл SQLite для одного режима и общего бюджета")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--simulate", action="store_true", help="Только локальные заглушки")
    group.add_argument("--send", action="store_true", help="Оплачиваемые пробы, ключи только из окружения")
    p.add_argument("--watch", action="store_true", help="Повторять до Ctrl+C, по умолчанию один обход")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1, help="Одновременных проверок")
    p.add_argument("--notify", action="store_true", help="С --send разрешить вебхук KYA_MONITOR_WEBHOOK")
    h = sub.add_parser("history", allow_abbrev=False, help="Сводка и уведомления из журнала")
    h.add_argument("--db", type=Path, required=True)
    h.add_argument("--hours", type=int, default=24)
    h.add_argument("--target", help="Только одна метка проверки")
    h.add_argument("--tail", type=int, default=0, help="Показать до 1000 последних измерений на метку")
    b = sub.add_parser("reconcile", allow_abbrev=False, help="Сверить тариф и локальную выписку USD")
    b.add_argument("--db", type=Path, required=True)
    b.add_argument("--statement", type=Path, required=True, help="JSON для одного подключения")
    b.add_argument("--tolerance-usd", default="0", help="Допуск USD на один запрос")


def _outcome(row, failure):
    if failure:
        return failure
    if row["status"] == "PASS":
        return "ok"
    status = row["http"][-1] if row["http"] else None
    if status in (401, 403, 407):
        return "access"
    if status in (402, 429):
        return "quota"
    if status == 408:
        return "timeout"
    if (status and status >= 500) or row["reason"] in ("upstream_error", "empty_response"):
        return "upstream"
    if row["scenario"] in ("text.sse", "speed.sse") and row["reason"] == "invalid_stream":
        # A broken text probe is unusable even after HTTP 200. This does not assign blame.
        return "stream"
    if status and status != 200 and row["scenario"] != "reject_limit.json":
        return "request"
    if row["status"] == "FAIL":
        return "contract"
    return "unknown"


def _metrics(clocks, cap):
    if not clocks:
        return Timing().metrics()
    metrics = clocks[0].metrics()
    durations = [c.metrics()["total_ms"] for c in clocks]
    elapsed = round(sum(durations), 3) if None not in durations else None
    counts = [c.tokens for c in clocks]
    tokens = sum(counts) if all(n is not None and 0 < n <= cap for n in counts) else None
    metrics.update(
        total_ms=elapsed,
        output_tokens=tokens,
        tps=round(tokens * 1000 / elapsed, 3) if tokens and elapsed else None,
    )
    return metrics


def _measure(p, key, now, block, sample=None):
    clocks = []
    calls, failure = 0, None
    observations = []
    last_end = None

    def exchange(request):
        nonlocal failure
        if key is None:
            if p.audit:
                return economy.synthetic(p, request, sample)
            if request.scenario == "speed.sse":
                raw = demo._text(request.target.api, SPEED_TEXT, True)["sse"]
                return core.Reply(200, "text/event-stream", raw)
            return demo.transport(request)
        clock = Timing(include_usage=p.include_usage)
        if p.audit:
            clock.id_source = p.audit.source
        clocks.append(clock)
        try:
            return live._post(request, p.endpoint, key, p.tokens, timing=clock, timeout=p.timeout)
        except TimeoutError:
            failure = "timeout"
            raise
        except (OSError, http.client.HTTPException):
            failure = "network"
            raise

    def send(request):
        nonlocal calls, failure, last_end
        gap_ms = None
        if last_end is not None and key is not None:
            if p.audit.gap:
                time.sleep(p.audit.gap)
            gap_ms = round((time.monotonic() - last_end) * 1000, 3)
        if key is not None and int(time.time()) // 86400 != now // 86400:
            # Never spend yesterday's reservation on a second turn after UTC midnight.
            failure = "unknown" if calls else "budget"
            raise RuntimeError
        calls += 1
        reply = None
        try:
            reply = exchange(request)
            return reply
        finally:
            if p.audit:
                last_end = time.monotonic()
                observations.append(
                    economy.observation(p, calls, reply, clocks[-1] if clocks else None, gap_ms)
                )

    if block:
        return dict(outcome=block, http=None, calls=0, reason=block, stream_tps=None, **Timing().metrics())
    row = core.run_suite([p.target], {p.name: send}, max_calls=p.case.calls, scenarios=[p.case])["rows"][0]
    reason = failure or row["reason"]
    values = _metrics(clocks, p.tokens)
    rate = None
    if p.case.name == "speed.sse" and values["output_tokens"] and row["status"] == "PASS":
        rate = clocks[0].stream_rate()
    return dict(
        outcome=_outcome(row, failure),
        reason=reason,
        calls=calls,
        http=row["http"][-1] if len(row["http"]) == calls and calls else None,
        stream_tps=rate,
        **({"economics": economy_report.series(p, observations)} if p.audit else {}),
        **values,
    )


def _emit(data):
    print(json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")), flush=True)


def _run(args, schedule, ledger):
    """Only this thread can reserve funds, change the schedule and publish outcomes."""
    mode = "simulate" if args.simulate else "send"
    ledger.initialize(schedule, mode)
    active = {}
    remaining = {p.name for p in schedule.probes}
    started = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            now = int(time.time())
            slots = {name: at for name, at in ledger.slots().items() if name in remaining}
            due = sorted(
                (p for p in schedule.probes if slots.get(p.name, now + 1) <= now),
                key=lambda p: slots[p.name],
            )
            for p in due:
                if len(active) >= args.workers:
                    break
                key = None if args.simulate else os.environ.get(p.endpoint.env, "")
                configured = args.simulate or bool(re.fullmatch(r"[!-~]{1,4096}", key))
                claim = ledger.claim(p, schedule, now, configured=configured)
                if claim is None:
                    continue
                started = True
                sid, block, missed = claim
                remaining.remove(p.name)
                del slots[p.name]
                active[pool.submit(_measure, p, key, now, block, sid)] = (p, sid, missed)

            if not active and not args.watch:
                if not started:
                    upcoming = ledger.slots()
                    _emit({"mode": mode, "due": 0, "next_at": min(upcoming[n] for n in remaining)})
                return 0
            delay = 30
            if len(active) < args.workers and slots:
                delay = min(delay, max(0, min(slots.values()) - int(time.time())))
            if not active:
                time.sleep(delay)
                continue
            done, _ = wait(active, timeout=delay, return_when=FIRST_COMPLETED)
            for future in done:
                p, sid, missed = active.pop(future)
                if args.watch:
                    remaining.add(p.name)
                result = ledger.finish(p, sid, future.result(), ended=int(time.time()), notify=args.notify)
                for event in result["events"]:
                    if args.notify:
                        ledger.delivered(event, notify.deliver(event))
                _emit(dict(mode=mode, missed=missed, **result))


def main(args, load):
    try:
        if args.command == "reconcile":
            document = load(args.statement)
            with closing(connect(args.db, read_only=True)) as db:
                db.execute("BEGIN")
                result = economy_report.reconcile(db, document, args.tolerance_usd)
                _emit(result)
                return 0 if result["status"] == "match" else 1
        if args.command == "history":
            check(1 <= args.hours <= 24 * 366 and 0 <= args.tail <= 1000)
            now = int(time.time())
            with closing(connect(args.db, read_only=True)) as db:
                _emit(Ledger(db).report(now, now - args.hours * 3600, args.target, tail=args.tail))
            return 0
        check(not args.notify or args.send)
        schedule = parse(load(args.config), directory=args.config.parent)
        if not (args.simulate or args.send):
            check(not args.watch)
            _emit(schedule.plan())
            return 0
        if not args.db or args.db.suffix.lower() not in (".sqlite", ".sqlite3", ".db"):
            raise live.SettingsError("Укажите отдельный --db с расширением .sqlite, .sqlite3 или .db.")
        if args.notify:
            notify._destination(os.environ["KYA_MONITOR_WEBHOOK"])
        with closing(connect(args.db)) as db:
            return _run(args, schedule, Ledger(db))
    except KeyboardInterrupt:
        return 130
    except live.SettingsError as error:
        print(str(error), file=sys.stderr)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OSError,
        RecursionError,
        OverflowError,
        sqlite3.Error,
    ):
        print("Проверьте конфигурацию, режим базы и метки проверок. См. MONITORING.md.", file=sys.stderr)
    return 2
