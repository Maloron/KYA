"""Offline trust decision and costed inspection schedules."""

import json
import sys
from pathlib import Path

from . import cadence, trust
from .bank_cli import _documents
from .baseline import EvidenceError


def register(sub):
    p = sub.add_parser("trust", allow_abbrev=False, help="Сверить API, Dubias и журнал качества")
    p.add_argument("--bank", type=Path, required=True, help="Банк API")
    p.add_argument("--report", type=Path, required=True, nargs="+", action="extend", help="Отчёты live")
    p.add_argument("--fp-bank", type=Path, help="Отдельный банк отпечатков")
    p.add_argument("--fp-report", type=Path, nargs="+", action="extend", help="Отдельные отчёты Dubias")
    p.add_argument("--monitor-config", type=Path, help="Настройки проверок качества")
    p.add_argument("--cadence", type=Path, help="Сверить состав расширенной проверки с планом")
    p.add_argument("--db", type=Path, help="Журнал monitor в режиме send, только чтение")
    p.add_argument(
        "--routes-verified", action="store_true", help="Проверены разные маршруты за общим адресом"
    )
    p.add_argument("--max-age-days", type=int, default=30, help="Срок годности эталона в днях")
    p.add_argument("--out", type=Path)
    p.add_argument("--json", action="store_true")
    cal = sub.add_parser("cadence", allow_abbrev=False, help="Запланировать проверки и посчитать расходы")
    commands = cal.add_subparsers(dest="operation", required=True)
    for name, description in (
        ("plan", "Смета за месяц"),
        ("events", "Задания на дату"),
        ("simulate", "Прогон на локальных примерах"),
        ("template", "Шаблон monitor только для текста и качества"),
    ):
        cmd = commands.add_parser(name, allow_abbrev=False, help=description)
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument("--out", type=Path)
        if name == "plan":
            cmd.add_argument("--month", required=True, help="ГГГГ-ММ")
            cmd.add_argument("--include-onboarding", action="store_true")
            cmd.add_argument("--margin-pct", type=int, default=20)
            cmd.add_argument("--json", action="store_true")
        elif name != "template":
            cmd.add_argument("--date", required=True, help="ГГГГ-ММ-ДД по UTC")
            cmd.add_argument("--onboarding", action="store_true", help="Только разовая приёмка")


def _execute(args, load):
    if args.command == "cadence":
        from . import cadence_run

        config = load(args.config)
        if args.operation == "plan":
            return cadence.plan(
                config, args.month, include_onboarding=args.include_onboarding, margin_pct=args.margin_pct
            )
        if args.operation == "template":
            return cadence_run.monitor_config(config)
        if args.operation == "events":
            return {
                "format": "kya.cadence.events/1",
                "events": cadence_run.tasks(config, args.date, onboarding=args.onboarding),
            }
        return cadence_run.simulate(config, args.date, onboarding=args.onboarding)
    paths = [args.bank, *args.report, *(args.fp_report or [])]
    if args.fp_bank:
        paths.append(args.fp_bank)
    if args.monitor_config:
        paths.append(args.monitor_config)
    if args.cadence:
        paths.append(args.cadence)
    docs = _documents(paths, load)
    schedule = docs.pop() if args.cadence else None
    config = docs.pop() if args.monitor_config else None
    fp_bank = docs.pop() if args.fp_bank else None
    n = len(args.report) + 1
    return trust.assess(
        docs[0],
        docs[1:n],
        fp_bank=fp_bank,
        fp_reports=docs[n:] or None,
        schedule=schedule,
        config=config,
        db=args.db,
        directory=args.monitor_config.parent if args.monitor_config else Path("."),
        routes_verified=args.routes_verified,
        max_age_days=args.max_age_days,
    )


def main(args, load):
    try:
        result = _execute(args, load)
        if getattr(args, "json", True):
            text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        elif args.command == "trust":
            text = trust.describe(result)
        else:
            text = cadence.describe(result)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8", newline="\n") as file:
                file.write(text + "\n")
        else:
            try:
                print(text)
            except UnicodeEncodeError:
                sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        return int(args.command == "trust" and result["status"] != "CONSISTENT")
    except EvidenceError as exc:
        print(str(exc), file=sys.stderr)
    except FileExistsError:
        print("Файл уже есть. Укажите другой путь.", file=sys.stderr)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        IndexError,
        RecursionError,
    ):
        print("Проверьте настройки, цены, формат, дату и совместимость отчётов.", file=sys.stderr)
    return 2
