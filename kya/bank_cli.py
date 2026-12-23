"""Offline commands for building, listing and comparing a local reference bank."""

import json
import sys
from pathlib import Path

from . import bank
from .baseline import EvidenceError


def register(sub):
    p = sub.add_parser("bank", allow_abbrev=False, help="Работать с локальным банком эталонов")
    commands = p.add_subparsers(dest="bank_command", required=True)
    build = commands.add_parser("build", allow_abbrev=False, help="Создать или дополнить банк")
    sources = build.add_mutually_exclusive_group(required=True)
    sources.add_argument("--report", action="extend", nargs="+", type=Path, help="JSON-отчёты live")
    sources.add_argument("--baseline", action="extend", nargs="+", type=Path, help="Готовые эталоны KYA")
    build.add_argument("--gateway-control", action="store_true", help="Взять сторону шлюза из отчётов live")
    build.add_argument("--platform", choices=bank.PLATFORMS, help="Подтверждённая площадка эталонов")
    build.add_argument(
        "--upstream-api", choices=bank.contract.APIS, help="Проверенный API поставщика за шлюзом"
    )
    build.add_argument("--extend", type=Path, help="Дополнить копию существующего банка")
    build.add_argument("--replace", action="store_true", help="Заменить совпавшие эталоны в копии")
    build.add_argument("--out", type=Path, required=True, help="Новый файл банка JSON")

    inventory = commands.add_parser("list", allow_abbrev=False, help="Показать эталоны банка")
    compare = commands.add_parser("compare", allow_abbrev=False, help="Сравнить маршрут с эталонами")
    for cmd in (inventory, compare):
        cmd.add_argument("--bank", type=Path, required=True, help="Файл банка JSON")
        cmd.add_argument("--json", action="store_true", help="Результат в JSON")
        cmd.add_argument("--out", type=Path, help="Создать новый файл результата")
    compare.add_argument(
        "--report", action="extend", nargs="+", type=Path, required=True, help="Отчёты live одного маршрута"
    )
    compare.add_argument(
        "--routes-verified", action="store_true", help="Подтверждаю разные маршруты за одним адресом"
    )
    compare.add_argument(
        "--max-age-days", type=int, default=30, help="Предельный возраст данных, по умолчанию 30 суток"
    )


def _documents(paths, load):
    if len(paths) > 500 or sum(p.stat().st_size for p in paths) > 64 * 1024 * 1024:
        raise EvidenceError("Допустимо до 500 файлов общим размером до 64 МиБ, включая банк.")
    docs = [load(p) for p in paths]
    if not all(isinstance(doc, dict) for doc in docs):
        raise EvidenceError("В каждом файле нужен объект JSON.")
    return docs


def _execute(args, load):
    if args.bank_command == "build":
        if args.gateway_control and args.baseline:
            raise EvidenceError("Параметр --gateway-control применим только к отчётам --report.")
        if args.replace and not args.extend:
            raise EvidenceError("Для замены эталонов укажите исходный банк через --extend.")
        paths = args.report or args.baseline
        docs = _documents([*paths, args.extend] if args.extend else paths, load)
        existing = docs.pop() if args.extend else None
        return bank.build(
            reports=docs if args.report else (),
            baselines=docs if args.baseline else (),
            gateway_control=args.gateway_control,
            platform=args.platform,
            upstream_api=args.upstream_api,
            extend=existing,
            replace=args.replace,
        )
    if args.bank_command == "list":
        return bank.inventory(_documents([args.bank], load)[0])
    data, *reports = _documents([args.bank, *args.report], load)
    return bank.compare(data, reports, routes_verified=args.routes_verified, max_age_days=args.max_age_days)


def main(args, load):
    try:
        result = _execute(args, load)
        building = args.bank_command == "build"
        if building or args.json:
            text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        else:
            text = bank.describe(result)
        if args.out:
            # A newly built bank must fit the shared loader's per-file limit.
            if building and len(text.encode("utf-8")) + 1 > 16 * 1024 * 1024:
                raise EvidenceError("Банк больше 16 МиБ. Разделите эталоны на несколько банков.")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8", newline="\n") as file:
                file.write(text + "\n")
        if building:
            text = f"Эталонов в банке · {len(result['entries'])}"
        if building or not args.out:
            try:
                print(text)
            except UnicodeEncodeError:
                sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        if args.bank_command == "compare" and result["status"] not in {"MATCH", "MULTIPLE_MATCHES"}:
            return 1
        return 0
    except EvidenceError as exc:
        print(str(exc), file=sys.stderr)
    except FileExistsError:
        print("Файл уже есть. Укажите другой путь.", file=sys.stderr)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        RecursionError,
        OverflowError,
    ):
        print("Проверьте банк, формат отчётов, путь и версию KYA.", file=sys.stderr)
    return 2
