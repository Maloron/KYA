"""Only live or monitor with --send call models. sync --fetch reads the public catalog."""

import argparse
import json
import sys
from pathlib import Path

from . import catalog, contract, core, demo, dubias, extended
from .common import parse_json
from .matrix_report import chat_note

_TITLES = {
    "text": "Текст",
    "tool": "Вызов инструмента и возврат результата",
    "no_tool": "Запрет вызова",
    "structured": "Ответ по JSON Schema",
    "refs": "Вложенные ссылки в схеме инструмента",
    "auto": "Автоматический выбор инструмента",
    "required": "Обязательный выбор инструмента",
    "parallel": "Два параллельных вызова",
    "image": "Распознавание цветов на изображении",
    "pdf": "Чтение кода из PDF",
    "dialogue": "Диалог из трёх ходов с проверкой истории",
    "reasoning": "Признаки включённых рассуждений",
    "reasoning_off": "Отключение рассуждений",
    "usage": "Согласованность счётчиков токенов",
    "limit": "Ограничение длины ответа",
    "reject_limit": "Отказ при отрицательном лимите",
}


def load(path):
    with Path(path).open("rb") as f:
        raw = f.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("input too large")
    return parse_json(raw)


def collect(args):
    result = {"version": "kya/1"}
    if args.command in ("plan", "suite"):
        cases = extended.profile(args.profile)
        result["profile"] = args.profile
        models = catalog.load_catalog(args.catalog) if args.matrix or args.catalog else None
    if args.command == "plan":
        return {
            **result,
            "plan": core.plan(
                (core.Target(n, args.api, args.model, gateway_chat=args.gateway_chat) for n in args.target),
                cases,
                catalog=models,
            ),
        }
    if args.command == "suite":
        if args.api is not None or args.model is not None or models is not None or args.gateway_chat:
            if not args.api or not args.model:
                raise ValueError("specify both API and model")
            targets = [core.Target(args.api, args.api, args.model, gateway_chat=args.gateway_chat)]
            models = models or catalog.load_catalog()
        else:
            targets = [core.Target(api, api, "offline-example") for api in contract.APIS]
        peers = {target.name: demo.transport for target in targets}
        limit = core.plan(targets, cases, catalog=models)["max_calls"]
        suite = core.run_suite(targets, peers, max_calls=limit, scenarios=cases, catalog=models)
        return {**result, "suite": suite}
    if args.command == "demo":
        result["demo"] = [contract.replay(demo.simulate(api)) for api in contract.APIS]
        result["demo"] += [contract.replay(demo.simulate(api, True)) for api in ("messages", "chat")]
    if args.command == "verify":
        result["replay"] = contract.replay(load(args.file))
        return result
    if args.control and not args.dubias:
        raise ValueError("controls require an input file")
    if args.dubias:
        result["dubias"] = dubias.summarize(load(args.dubias), tuple(args.control))
    if len(result) == 1:
        raise ValueError("missing sources")
    return result


def _selection(plan):
    if "by_target" not in plan:
        return []
    out = [f"Матрица · {plan['catalog'][:12]}", ""]
    for name, info in plan["by_target"].items():
        out.append(f"**{name}** · `{info['model']}` · {info['api']}")
        if info["source"]:
            out.append(f"Источник · {info['source']} · {info['as_of']} · режим {info['mode']}")
        if note := chat_note(info):
            out.append(f"Chat · {note}")
        out.append(
            f"В плане {len(info['run'])}, пропущено {len(info['skip'])}, до {info['max_calls']} вызовов."
        )
        if info["run"]:
            out.append("В плане · " + ", ".join(info["run"]))
        for reason in dict.fromkeys(info["skip"].values()):
            names = [case for case, why in info["skip"].items() if why == reason]
            out.append(f"- Пропуск · {reason} · " + ", ".join(names))
        out.append("")
    return out


def markdown(data):
    out = ["# KYA: KnowYourApi", "", "Локальный отчёт. Новых запросов к моделям нет.", ""]
    if "plan" in data:
        p = data["plan"]
        out += [
            "## План без отправки",
            "",
            f"Профиль · {data['profile']}",
            f"Подключения · {', '.join(p['targets'])}",
            f"Сценариев в профиле · {len(p['scenarios'])}",
            f"Максимум вызовов адаптера · {p['max_calls']}",
            "",
            *_selection(p),
        ]
    if "suite" in data:
        s = data["suite"]
        good = sum(r["status"] == "PASS" for r in s["rows"])
        executed = sum(r["status"] != "SKIPPED" for r in s["rows"])
        headings = {
            "messages": "Claude Messages",
            "chat": "OpenAI Chat",
            "responses": "OpenAI Responses",
            "gemini": "Gemini",
        }
        columns = [headings[key] for key in s["plan"]["targets"]]
        out += [
            f"## Локальная проверка ядра · {data['profile']}",
            "",
            *_selection(s["plan"]),
            f"Пройдено **{good} из {executed}** запущенных проверок. Вызовов заглушек · {s['calls']}.",
            "",
            "| Сценарий | Формат | " + " | ".join(columns) + " |",
            "|---|---|" + "---|" * len(columns),
        ]
        for key in s["plan"]["scenarios"]:
            name, mode = key.rsplit(".", 1)
            cells = [r["status"] for r in s["rows"] if r["scenario"] == key]
            out.append(f"| {_TITLES.get(name, name)} | {mode.upper()} | " + " | ".join(cells) + " |")
        for row in s["rows"]:
            if row["status"] not in ("PASS", "SKIPPED"):
                out.append(f"\n- {row['api']} · {row['scenario']} · {row['reason']}")
        out += ["", "Все ответы дала локальная заглушка. Оценивать поставщиков по этим результатам нельзя."]
    if "demo" in data or "replay" in data:
        if "demo" in data:
            out += [
                "## KYA · Синтетическая проверка двух ходов",
                "",
                (
                    "Локальная заглушка проверяет связь вызова и результата. "
                    "Эти данные не оценивают поставщиков."
                ),
                "",
            ]
            rows = data["demo"]
        else:
            out += ["## KYA · Проверка сохранённой цепочки", ""]
            rows = [data["replay"]]
        out += ["| API | Первый ход | Второй ход | Возврат результата |", "|---|---|---|---|"]
        for row in rows:
            mode = "SSE" if row["stream_first"] else "JSON"
            final_mode = "SSE" if row["stream_final"] else "JSON"
            out.append(f"| {row['api']} | {mode} | {final_mode} | {row['status']} |")
        out.append("")
    if "dubias" in data:
        s = data["dubias"]
        out += [
            "## Dubias · Импорт результатов",
            "",
            (
                f"Всего серий {s['series']}. На первом месте заявленная модель у {s['top1']} из "
                f"{s['scored']} оценённых серий. Без оценки {s['invalid']}."
            ),
            "",
            "Первое место показывает сходство с эталоном. Совместимость API проверяется отдельно.",
            "",
            "| Маршрут | Заявлена | Первое место | Ранг заявленной | Наблюдение |",
            "|---|---|---|---:|---|",
        ]
        for row in s["rows"]:
            rank = row["rank"]
            if not rank:
                note = f"HTTP {row['http']}" if row["http"] else "Нет оценки"
            elif row["discordant_controls"]:
                note = "Контроли расходятся"
            else:
                note = "Совпадение" if rank == 1 else "Есть расхождение"
            out.append(f"| {row['tag']} | {row['model']} | {row['top'] or '—'} | {rank or '—'} | {note} |")
        if s["skipped"]:
            out.append("\nНе запускались после остановки запросов · " + ", ".join(s["skipped"]))
        if s["no_reference"]:
            out.append("\nТочного ID в банке нет. Запросов для Dubias не было.")
        out.append("")
    return "\n".join(out)


def _matrix_command(args):
    from . import matrix_report, model_import

    base = catalog.load_catalog(args.catalog)
    if args.command == "discover":
        rows = model_import.discover(load(args.litellm), base, as_of=args.as_of)
        if args.json:
            return json.dumps(rows, indent=2)
        return "\n".join(
            [
                "# KYA · Кандидаты для проверки",
                "",
                f"Новых пар модели и API · {len(rows)}. Матрица не менялась.",
                "",
                "| Модель | API | Дата источника |",
                "|---|---|---|",
                *(f"| `{r['id']}` | {r['api']} | {r['as_of']} |" for r in rows),
            ]
        )
    if args.command == "draft":
        rows = model_import.draft(load(args.litellm), args.model, as_of=args.as_of)
        if not args.refresh:
            known = {(entry.id, entry.api) for entry in base.entries}
            rows = [row for row in rows if (row["id"], row["api"]) not in known]
            if not rows:
                return base.export()
        return catalog.update(base, rows).export()
    if args.diff:
        other = catalog.load_catalog(args.diff)
        items = matrix_report.diff(base.document(), other.document())
        return json.dumps(items, indent=2) if args.json else matrix_report.changes(items)
    return base.export() if args.json else matrix_report.markdown(base.document())


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Default argparse errors can echo an accidentally pasted key or URL.
        self.print_usage(sys.stderr)
        self.exit(2, "Проверьте параметры команды через --help. Ключи через аргументы не принимаются.\n")


def main(argv=None):
    cli = _Parser(prog="python -m kya", description="KYA · KnowYourApi", allow_abbrev=False)
    sub = cli.add_subparsers(dest="command", required=True)
    commands = {
        "suite": "Проверить установку на заглушках",
        "plan": "Рассчитать план по списку подключений",
        "demo": "Показать пример двухходового диалога",
        "report": "Прочитать результаты Dubias",
        "identity": "Сопоставить повторные проверки Dubias по локальным отчётам",
        "recheck": "Рассчитать повторы Dubias с парным контролем без отправки",
        "acceptance": "Сверить требования приложения и обещания поставщика с отчётом live",
        "judge": "Проверить оценки судьи по слепым парным сравнениям",
        "verify": "Проверить сохранённую цепочку",
        "matrix": "Показать или сравнить каталоги моделей",
        "draft": "Подготовить изменения каталога",
        "discover": "Найти новые модели в локальном снимке",
    }
    for cmd, title in commands.items():
        p = sub.add_parser(cmd, allow_abbrev=False, help=title)
        if cmd == "recheck":
            p.add_argument("--max-calls", type=int, required=True)
            p.add_argument("--budget-usd", required=True, help="Остаток бюджета для всех новых вызовов")
            p.add_argument("--candidate-usd", required=True, help="Резерв на вызов проверяемой модели")
            p.add_argument("--reference-usd", required=True, help="Резерв на один вызов контроля")
        if cmd == "identity":
            p.add_argument(
                "--before", action="extend", nargs="+", type=Path, help="Более ранние серии для сравнения"
            )
        if cmd in ("identity", "recheck"):
            p.add_argument(
                "--report",
                action="extend",
                nargs="+",
                type=Path,
                required=True,
                help="Сохранённые JSON-отчёты live",
            )
        if cmd == "acceptance":
            p.add_argument(
                "--config", type=Path, required=True, help="Требования к конкретной модели и API"
            )
            p.add_argument("--report", type=Path, required=True, help="Сохранённый JSON-отчёт live")
        if cmd == "judge":
            p.add_argument(
                "--ratings", type=Path, required=True, help="Локальные оценки без текстов ответов"
            )
        if cmd in ("plan", "suite", "matrix", "draft", "discover"):
            p.add_argument("--catalog", type=Path, help="Свой файл каталога моделей")
        if cmd in ("plan", "suite"):
            p.add_argument("--profile", choices=extended.PROFILES, default="basic")
            p.add_argument("--matrix", action="store_true", help="Применить встроенную матрицу")
            p.add_argument(
                "--gateway-chat", action="store_true", help="Включить пробы совместимости Chat на шлюзе"
            )
            p.add_argument("--api", choices=contract.APIS, required=cmd == "plan")
            p.add_argument("--model", required=cmd == "plan")
        if cmd == "verify":
            p.add_argument("file", type=Path)
        elif cmd == "plan":
            p.add_argument("--target", action="append", required=True)
        elif cmd == "matrix":
            p.add_argument("--diff", type=Path, help="Сравнить с другим каталогом")
        elif cmd in ("draft", "discover"):
            p.add_argument("--litellm", type=Path, required=True)
            if cmd == "draft":
                p.add_argument("--model", action="append", required=True)
                p.add_argument(
                    "--refresh", action="store_true", help="Обновить существующие строки в копии"
                )
            p.add_argument("--as-of")
        elif cmd not in ("suite", "identity", "acceptance", "judge", "recheck"):
            p.add_argument("--dubias", type=Path, metavar="RESULTS_JSON")
            p.add_argument("--control", action="append", default=[], metavar="TAG")
        p.add_argument("--json", action="store_true", help="Результат в JSON")
        p.add_argument("--out", type=Path, help="Создать новый файл результата")
    from . import bank_cli, baseline, live, monitor, observe, sync, ui_server, workflow_cli

    bank_cli.register(sub)
    workflow_cli.register(sub)
    baseline.register(sub)
    live.register(sub)
    monitor.register(sub)
    observe.register(sub)
    sync.register(sub)
    ui_server.register(sub)
    args = cli.parse_args(argv)
    if args.command == "ui":
        return ui_server.main(args)
    if args.command in ("trust", "cadence"):
        return workflow_cli.main(args, load)
    if args.command == "bank":
        return bank_cli.main(args, load)
    if args.command == "observe":
        return observe.main(args, load)
    if args.command in ("monitor", "history", "reconcile", "reserve", "triage"):
        return monitor.main(args, load)
    if args.command == "live":
        return live.main(args)
    if args.command == "sync":
        return sync.main(args)
    if args.command in ("baseline", "assess"):
        return baseline.main(args, load)
    try:
        data = {}
        if args.command in ("matrix", "draft", "discover"):
            result = _matrix_command(args)
        elif args.command == "judge":
            from . import judge

            summary = judge.summarize(load(args.ratings))
            result = (
                json.dumps(summary, ensure_ascii=False, indent=2) if args.json else judge.describe(summary)
            )
        elif args.command == "acceptance":
            from . import acceptance

            data = acceptance.evaluate(load(args.config), load(args.report))
            result = (
                json.dumps(data, ensure_ascii=False, indent=2) if args.json else acceptance.describe(data)
            )
        elif args.command in ("identity", "recheck"):
            from . import identity, recheck

            paths = args.report + (getattr(args, "before", None) or [])
            if len(paths) > 100 or sum(p.stat().st_size for p in paths) > 64 * 1024 * 1024:
                raise ValueError
            reports = [load(p) for p in args.report]
            if args.command == "identity":
                before = [load(p) for p in args.before] if args.before else None
                summary = identity.summarize(reports, before=before)
                describe = identity.describe
            else:
                summary = recheck.plan(
                    reports,
                    max_calls=args.max_calls,
                    budget_usd=args.budget_usd,
                    candidate_usd=args.candidate_usd,
                    reference_usd=args.reference_usd,
                )
                describe = recheck.describe
            result = json.dumps(summary, ensure_ascii=False, indent=2) if args.json else describe(summary)
        else:
            data = collect(args)
            result = json.dumps(data, ensure_ascii=False, indent=2) if args.json else markdown(data)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as file:
                file.write(result + "\n")
        else:
            try:
                print(result)
            except UnicodeEncodeError:
                # Windows pipes can default to a legacy encoding lacking Markdown symbols.
                sys.stdout.buffer.write((result + "\n").encode("utf-8"))
    except contract.Violation as error:
        print(f"FAIL · {error}", file=sys.stderr)
        return 1
    except FileExistsError:
        print("Файл уже есть. Укажите другой путь.", file=sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, RecursionError):
        print("Некорректные данные или недоступный путь. Проверьте формат и параметры.", file=sys.stderr)
        return 2
    if args.command == "acceptance":
        return 0 if data["verdict"] == "PASS" else 1
    if "suite" in data and (
        not data["suite"]["calls"]
        or any(r["status"] not in ("PASS", "SKIPPED") for r in data["suite"]["rows"])
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
