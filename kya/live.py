"""Opt-in HTTPS runner for synthetic checks. Only this module contacts models."""

import getpass
import http.client
import json
import os
import re
import sys
import warnings
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

from . import baseline, core, extended, hosting
from .catalog import load_catalog
from .common import label
from .matrix_report import chat_note
from .usage import LIMIT_FIELDS

# Base paths include the API version. Only a separate, explicit key is used for custom hosts.
DEFAULTS = {
    "chat": ("https://api.openai.com/v1", "OPENAI_API_KEY", "/chat/completions"),
    "responses": ("https://api.openai.com/v1", "OPENAI_API_KEY", "/responses"),
    "messages": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", "/messages"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY", ""),
}
FIXED = {"usage": 128, "limit": 16, "reject_limit": -1, "reasoning": 2048, "reasoning_off": 128}
MAX_BYTES = 8 * 1024 * 1024


class SettingsError(ValueError):
    """Only constant instructions may be displayed to the user."""


def register(sub):
    p = sub.add_parser("live", allow_abbrev=False, help="План или вызов API со своим ключом")
    p.add_argument("--api", choices=DEFAULTS, required=True)
    p.add_argument("--model", required=True, help="ID модели без ключей и параметров URL")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--case", action="append", help="Можно повторять. По умолчанию text.json")
    group.add_argument("--profile", choices=extended.PROFILES)
    p.add_argument("--matrix", action="store_true", help="Учесть встроенный каталог моделей")
    p.add_argument("--catalog", type=Path, help="Учесть свой каталог вместо встроенного")
    p.add_argument("--base-url", help="HTTPS-адрес шлюза вместе с версией API")
    p.add_argument("--gateway-auth", choices=("native", "bearer"), default="native")
    p.add_argument("--gateway-model", help="Имя той же модели на шлюзе")
    p.add_argument(
        "--gateway-chat",
        action="store_true",
        help="Проверить поддержку Chat сверх нативного API по матрице",
    )
    p.add_argument("--route-tag", help="Нейтральная метка закреплённого маршрута, например control-a")
    p.add_argument(
        "--platform", choices=hosting.PLATFORMS, help="Ожидаемая площадка маршрута. Не меняет запрос."
    )
    p.add_argument("--stream-profile", choices=("strict", "litellm"), default="strict")
    p.add_argument("--compare", action="store_true", help="Сравнить официальный API и шлюз")
    p.add_argument("--dubias-root", help="Доверенный локальный каталог Dubias с SDK и банком")
    p.add_argument("--fingerprint-only", action="store_true", help="Только Dubias, без сценариев API")
    p.add_argument("--max-calls", type=int, default=1, help="Предел запросов на весь запуск")
    p.add_argument("--max-tokens", type=int, default=None, help="Лимит обычного ответа, от 1 до 8192 (по умолчанию 2048, для --fingerprint-only 6144)")
    p.add_argument(
        "--max-transient-failures",
        type=int,
        default=MAX_TRANSIENT_FAILURES,
        help="Число временных сетевых сбоев (408/502/503/504/таймаут) подряд до остановки цели",
    )
    p.add_argument("--send", action="store_true", help="Выполнить план. Возможны списания")
    p.add_argument("--out", type=Path, help="Новый файл Markdown или JSON")
    p.add_argument("--json", action="store_true", help="Вывести JSON вместо Markdown")


def _key(env, host):
    value = os.environ.get(env)
    if not value and sys.stdin.isatty():
        # getpass can fall back to visible input. Abort before it does.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                value = getpass.getpass(f"Ключ для {host} ({env}, ввод скрыт) > ")
            except (getpass.GetPassWarning, EOFError, OSError):
                value = None
    if not value or not re.fullmatch(r"[!-~]{1,4096}", value):
        raise SettingsError(f"Задайте {env} или запустите в интерактивном терминале.")
    return value


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int | None
    path: str
    env: str
    model: str
    bearer: bool
    observations: dict[str, hosting.Observations] | None = field(default=None, compare=False, repr=False)


def _endpoint(args, gateway):
    base, env, suffix = DEFAULTS[args.api]
    model = args.model
    if gateway:
        base = args.base_url
        env = "KYA_GATEWAY_KEY"
        model = args.gateway_model or model
    label(model)
    if not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?(?:/[a-zA-Z0-9._~-]+)*/?", base):
        raise SettingsError("Нужен базовый HTTPS-адрес без логина, ключа, параметров и фрагмента.")
    parts = urlsplit(base)
    if not parts.hostname or parts.port == 0 or set(parts.path.split("/")) & {".", ".."}:
        raise SettingsError("Проверьте адрес шлюза.")
    if args.api == "gemini" and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", model):
        raise SettingsError("Для Gemini нужен короткий ID без префикса models/.")
    bearer = args.api in ("chat", "responses") or (gateway and args.gateway_auth == "bearer")
    return Endpoint(parts.hostname, parts.port, parts.path.rstrip("/") + suffix, env, model, bearer)


def _wire(req, endpoint, cap, *, include_usage=False):
    api = req.target.api
    body = dict(req.body)
    path = endpoint.path
    if api == "gemini":
        method = "streamGenerateContent?alt=sse" if req.stream else "generateContent"
        path += f"/models/{endpoint.model}:{method}"
        config = body["generationConfig"] = dict(body.get("generationConfig", {}))
    else:
        body["model"] = endpoint.model
        config = body
    if include_usage and api == "chat" and req.stream:
        body["stream_options"] = {**body.get("stream_options", {}), "include_usage": True}
    if req.scenario.split(".")[0] not in FIXED:
        config[LIMIT_FIELDS[api]] = cap
    payload = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return path, payload


def _post(req, endpoint, key, cap, *, timing=None, timeout=90):
    path, body = _wire(req, endpoint, cap, include_usage=timing is not None and timing.include_usage)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if req.stream else "application/json",
    }
    if req.target.api == "messages":
        headers["anthropic-version"] = "2023-06-01"
    if endpoint.bearer:
        headers["Authorization"] = "Bearer " + key
    else:
        headers["x-goog-api-key" if req.target.api == "gemini" else "x-api-key"] = key
    conn = http.client.HTTPSConnection(endpoint.host, port=endpoint.port, timeout=timeout)
    conn.debuglevel = 0  # Never inherit process-wide HTTP dumps of request bodies or authorization.
    try:
        if timing is not None:
            timing.start()
        conn.request("POST", path, body=body, headers=headers)
        sock = getattr(conn, "sock", None)
        if timing is not None:
            timing.arm(sock, timeout)
        response = conn.getresponse()
        mime = response.getheader("Content-Type") or ""
        if timing is not None:
            if timing.id_source and timing.id_source != "body":
                from .economy import id_hash

                fields = (
                    ("x-request-id", "request-id", "x-goog-request-id")
                    if timing.id_source == "auto"
                    else (timing.id_source,)
                )
                for field in fields:
                    timing.request_hash = id_hash(response.getheader(field))
                    if timing.request_hash:
                        timing.id_source = field
                        break
            data = timing.read(response, sock, timeout, MAX_BYTES, req, mime)
        else:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("response too large")
        if response.status == 200 and endpoint.observations is not None:
            group = "fingerprint" if req.scenario == "fingerprint.json" else "api"
            endpoint.observations[group].observe(getattr(response, "headers", ()), data)
        return core.Reply(response.status, mime, data)
    finally:
        if timing is not None:
            timing.finish()
        conn.close()


TRANSIENT_HTTP = (408, 502, 503, 504)
MAX_TRANSIENT_FAILURES = 3


class _Session:
    """Stop one target on fatal errors or repeated transient network failures. Never retry automatically."""

    def __init__(self, endpoint, key, cap, *, max_transient_failures=1):
        self.endpoint, self.key, self.cap = endpoint, key, cap
        self.max_transient = max_transient_failures
        self.transient_streak = 0
        self.stopped = False
        self.skipped = set()

    def __call__(self, req):
        if self.stopped:
            self.skipped.add(req.scenario)
            raise RuntimeError("stopped")
        try:
            reply = _post(req, self.endpoint, self.key, self.cap)
        except Exception:
            self.transient_streak += 1
            if self.transient_streak >= self.max_transient:
                self.stopped = True
            raise
        if reply.status in (200, 400, 422):
            self.transient_streak = 0
        elif reply.status in TRANSIENT_HTTP:
            self.transient_streak += 1
            if self.transient_streak >= self.max_transient:
                self.stopped = True
        else:
            self.stopped = True
        return reply


def _prepare(args):
    if getattr(args, "platform", None) and not args.route_tag:
        raise SettingsError("Для --platform укажите закреплённый маршрут через --route-tag и --base-url.")
    if args.route_tag is not None and (not args.base_url or not baseline.valid_tag(args.route_tag)):
        raise SettingsError("Для --route-tag нужны --base-url и короткая нейтральная метка маршрута.")
    if args.base_url == "" or args.gateway_model == "":
        raise SettingsError("Укажите непустой адрес и ID модели или уберите параметр.")
    if not args.base_url and (
        args.compare
        or args.gateway_model
        or args.gateway_auth != "native"
        or args.stream_profile != "strict"
    ):
        raise SettingsError("Для параметров шлюза и сравнения нужен --base-url.")
    if args.max_tokens is None:
        from .fingerprint_flow import DEFAULT_DUBIAS_MAX_TOKENS

        args.max_tokens = DEFAULT_DUBIAS_MAX_TOKENS if getattr(args, "fingerprint_only", False) else 2048
    if not 1 <= args.max_tokens <= 8192 or args.max_calls < 1:
        raise SettingsError("Проверьте --max-calls и --max-tokens.")
    if not 1 <= getattr(args, "max_transient_failures", MAX_TRANSIENT_FAILURES) <= 10:
        raise SettingsError("Проверьте --max-transient-failures (от 1 до 10).")
    if args.profile:
        cases = extended.profile(args.profile)
    else:
        available = {c.name: c for c in extended.profile("extended")}
        names = args.case or ["text.json"]
        if not set(names) <= available.keys() or len(set(names)) != len(names):
            raise SettingsError("Проверьте названия и повторы --case в методологии.")
        cases = tuple(available[name] for name in names)
    endpoints = {}
    if not args.base_url or args.compare:
        endpoints["reference"] = _endpoint(args, False)
    if args.base_url:
        endpoints["candidate"] = _endpoint(args, True)
    catalog = load_catalog(args.catalog) if args.matrix or args.catalog else None
    gateway_chat = getattr(args, "gateway_chat", False)
    if gateway_chat and (
        not catalog
        or args.api != "chat"
        or not args.base_url
        or endpoints["candidate"].host.rstrip(".") == urlsplit(DEFAULTS["chat"][0]).hostname
    ):
        raise SettingsError("Для --gateway-chat нужны --api chat, матрица и --base-url стороннего шлюза.")
    targets = [
        core.Target(
            name,
            args.api,
            args.model,
            args.stream_profile if name == "candidate" else "strict",
            gateway_chat=gateway_chat and name == "candidate",
        )
        for name in endpoints
    ]
    return cases, targets, endpoints, catalog


def _sessions(args, endpoints, budget):
    if not budget["max_calls"]:
        raise SettingsError("Нет применимых сценариев. Проверьте план без --send.")
    if budget["max_calls"] > args.max_calls:
        raise SettingsError(
            f"Максимальное число вызовов по плану — {budget['max_calls']}. Проверьте --max-calls."
        )
    sessions = {}
    active = core.active_targets(budget)
    for name, ep in endpoints.items():
        if name not in active:
            continue
        key = _key(ep.env, ep.host)
        if name == "candidate" and "reference" in sessions and sessions["reference"].key == key:
            raise SettingsError("Используйте разные ключи для шлюза и эталона.")
        observations = {kind: hosting.Observations() for kind in ("api", "fingerprint")}
        limit = getattr(args, "max_transient_failures", MAX_TRANSIENT_FAILURES)
        sessions[name] = _Session(
            replace(ep, observations=observations), key, args.max_tokens, max_transient_failures=limit
        )
    return sessions


def _explain(row):
    if "content_type" in row:
        info = row["content_type"]
        actual = {"missing": "тип отсутствует", "other": "неизвестный тип скрыт"}.get(
            info["actual"], f"получен {info['actual']}"
        )
        row["hint"] = (
            f"Ход {info['turn']}. Ожидался Content-Type {info['expected']}, {actual}. "
            "Проверьте, совпадает ли заголовок с форматом ответа."
        )
    elif row.get("stream_profile_hint") and row["target"] == "candidate":
        row["hint"] = (
            f"Ход {row['calls']}. KYA разобрал этот поток в режиме LiteLLM. "
            "Если клиент поддерживает такой формат, повторите сценарий с --stream-profile litellm. "
            "Повтор может стоить денег."
        )
    elif row["reason"] == "invalid_stream":
        row.pop("stream_profile_hint", None)
        row["hint"] = "Проверьте порядок событий, идентификаторы фрагментов и завершение потока."


def _execute(args, cases, targets, sessions, catalog):
    result = core.run_suite(
        targets,
        sessions,
        max_calls=args.max_calls,
        scenarios=cases,
        reference="reference" if args.compare else None,
        catalog=catalog,
    )
    for row in result["rows"]:
        if row["status"] != "SKIPPED" and row["scenario"] in sessions[row["target"]].skipped:
            result["calls"] -= row["calls"]
            row.update(status="SKIPPED", reason="target_stopped", calls=0)
            if "comparison" in row:
                row["comparison"] = "NOT_COMPARABLE"
        _explain(row)
    return result


def _markdown(data):
    lines = [
        "# KYA · " + ("Результаты запросов" if data["sent"] else "План без отправки"),
        "",
        f"Модель `{data['model']}` · {data['api']} · максимум запросов — {data['plan']['max_calls']}.",
        "",
    ]
    if not data["sent"]:
        lines += ["Для запуска нужны --send и достаточный --max-calls. Возможны списания.", ""]
    else:
        counts = Counter(r["status"] for r in data["rows"])
        lines += [
            f"Вызовов адаптера · {data['calls']}. " + " · ".join(f"{k} {v}" for k, v in counts.items()),
            "",
        ]
    if platform := data.get("run", {}).get("platform"):
        lines += [f"Ожидаемая площадка по настройкам оператора · {platform}.", ""]
    for side, groups in data.get("hosting", {}).items():
        for kind, info in groups.items():
            if info["http_200"]:
                lines += [
                    (
                        f"Среда · {side} · {kind} · {hosting.LABELS[info['hint']]} "
                        f"· HTTP 200 в {info['http_200']} вызовах."
                    ),
                    "",
                ]
    if "hosting" in data:
        lines += ["Признаки среды не подтверждают маршрут и версию модели.", ""]
    if "fingerprint" in data["plan"]:
        from .fingerprint_flow import describe

        lines += describe(data) + [""]
    for name, info in data["plan"].get("by_target", {}).items():
        if note := chat_note(info):
            lines += [f"**{name}** · {note}", ""]
    if not data["rows"]:
        return "\n".join(lines)
    lines += [
        "| Сторона | Проверка | Лимит выхода | HTTP | Итог | Причина | Сравнение |",
        "|---|---|---:|---|---|---|---|",
    ]
    for row in data["rows"]:
        cells = [
            row["target"],
            row["scenario"],
            str(data["limits"][row["scenario"]]),
            ", ".join(map(str, row.get("http", ()))),
            row["status"],
            row.get("reason"),
            row.get("comparison"),
        ]
        lines.append("| " + " | ".join(x or "—" for x in cells) + " |")
        if form := row.get("tool_input_format"):
            lines.append(f"| | {core.TOOL_INPUT_FORMAT[form]} | | | | | |")
        if row.get("reasoning_encrypted_mismatch"):
            lines.append(
                "| | Предупреждение — расхождение служебного поля `encrypted_content` в блоке `reasoning` | | | | | |"
            )
        for note in row.get("stream_adjustments", []):
            lines.append(f"| | Ход {note['turn']} | | | | {note['kind']} | |")
    hints = [row for row in data["rows"] if row.get("hint")]
    if hints:
        lines += ["", "## Подсказки", ""]
        for row in hints:
            lines.append(f"- `{row['target']}` · `{row['scenario']}` — {row['hint']}")
    return "\n".join(lines)


def main(args):
    started = False
    try:
        cases, targets, endpoints, catalog = _prepare(args)
        if args.dubias_root is not None and not args.dubias_root.strip():
            raise SettingsError("Укажите непустой путь к доверенному локальному каталогу Dubias.")
        if args.fingerprint_only:
            if not args.dubias_root or args.profile or args.case or args.matrix or args.catalog:
                raise SettingsError("Для --fingerprint-only укажите --dubias-root без сценариев и матрицы.")
            cases = ()
        budget = (
            core.plan(targets, cases, catalog=catalog)
            if cases
            else {"targets": list(endpoints), "scenarios": {}, "max_calls": 0}
        )
        if args.dubias_root:
            from . import fingerprint_flow

            if cases and not budget["max_calls"]:
                raise SettingsError("Нет проверок API. Для отдельной серии используйте --fingerprint-only.")
            if args.route_tag == "reference":
                raise SettingsError("Выберите отдельную метку для шлюза.")
            active = core.active_targets(budget)
            fingerprint_targets = [t for t in targets if t.name in active]
            detector = fingerprint_flow.prepare(args, fingerprint_targets, budget)
            if "candidate" in active:
                # This setting matters for repeatability but does not prove a distinct route.
                budget["fingerprint"]["auth_mode"] = "bearer" if endpoints["candidate"].bearer else "native"
            if args.fingerprint_only and args.send and not budget["fingerprint"]["available"]:
                raise SettingsError("В банке Dubias нет эталона этой модели. Запросов не было.")
        data = {"sent": args.send, "api": args.api, "model": args.model, "plan": budget}
        data["limits"] = {c.name: FIXED.get(c.name.split(".")[0], args.max_tokens) for c in cases}
        if args.out and args.out.exists():
            raise SettingsError("Файл уже есть. Укажите новый путь.")
        if args.send:
            data["run"] = baseline.stamp(args.route_tag, endpoints.get("candidate"))
            if args.route_tag:
                data["run"]["auth_mode"] = "bearer" if endpoints["candidate"].bearer else "native"
            if args.platform:
                data["run"]["platform"] = args.platform
            if (
                args.base_url
                and endpoints["candidate"].host.rstrip(".") == urlsplit(DEFAULTS[args.api][0]).hostname
            ):
                data["run"]["same_endpoint"] = True
            sessions = _sessions(args, endpoints, budget)
            prompts = (
                detector.challenges() if args.dubias_root and budget["fingerprint"]["available"] else None
            )
        else:
            data["rows"] = []
            for t in targets:
                skip = budget.get("by_target", {}).get(t.name, {}).get("skip", {})
                for c in cases:
                    data["rows"].append(
                        {
                            "target": t.name,
                            "scenario": c.name,
                            "status": "SKIPPED" if c.name in skip else "PLANNED",
                            "reason": skip.get(c.name),
                        }
                    )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") if args.out else nullcontext(sys.stdout) as dest:
            if args.send:
                started = True
                if cases:
                    data.update(_execute(args, cases, targets, sessions, catalog))
                    data["plan"] = budget
                else:
                    data.update(calls=0, rows=[], reference=None)
                if prompts:
                    fingerprint_flow.run(data, detector, prompts, fingerprint_targets, sessions)
                data["hosting"] = {
                    name: {kind: obs.report() for kind, obs in session.endpoint.observations.items()}
                    for name, session in sessions.items()
                }
            text = json.dumps(data, ensure_ascii=False, indent=2) if args.json else _markdown(data)
            try:
                print(text, file=dest)
            except UnicodeEncodeError:
                dest.buffer.write((text + "\n").encode("utf-8"))
        if args.send and any(row["status"] not in ("PASS", "SKIPPED") for row in data["rows"]):
            return 1
        if data.get("fingerprint_skipped") or any(
            s["decision"] != "scored" for s in data.get("scores", [])
        ):
            return 1
        return 0
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
    except KeyboardInterrupt:
        print("Остановлено. Уже отправленные запросы могут быть оплачены.", file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        if started:
            print("Отчёт не завершён. Часть запросов уже могла пройти. Проверьте расход.", file=sys.stderr)
        else:
            print("Проверьте параметры, доступ к файлам и каталог моделей.", file=sys.stderr)
    return 2
