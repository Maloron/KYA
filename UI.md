# KYA - Локальный веб-интерфейс (UI)

Локальная веб-панель поверх `service_http.py`, `service.sqlite`, read-only `monitor.sqlite`, `verdict.py` и `openrouter_latency.py`. Работает только на `127.0.0.1` / `localhost`, без облачного деплоя, без Node.js и без изменения существующих схем SQLite или JSON-контрактов (`kya.live/1`, `kya.trust/1`, `kya.service/1`).

## Что есть в интерфейсе

1. **Светофор (`провайдер x модель`):** 4 уровня (`OK`, `WARNING`, `CRITICAL`, `INCONCLUSIVE`), покрытие `N/7`, фильтры по провайдеру, модели, API и статусу.
2. **Карточка пары (клик по ячейке):** раскладка по всем 7 направлениям (`Uptime`, `Latency` с `TTFT`/`total_ms`, сравнением против OpenRouter и справочным `stream_tps`, `Cache`, `Tokens` с `base_overhead` и действующим порогом, `API compatibility`, `Model identity / Dubias` с `unscored_reason`, `Quality` с `format_warnings`).
3. **Сравнение с эталоном:** наглядный diff возможностей кандидата/реверсера против эталона (`compare_capabilities`: `missing_vs_reference` отдельно от `both_unsupported`) для настройки ограничений роутера.
4. **История и управление:** журнал проверок из `service.sqlite`, read-only лента замеров из `monitor.sqlite`, пауза/включение расписания, ручной запуск проверки пары (`API + Quality + Dubias`), просмотр `/models` и добавление моделей галочками.

## Быстрый старт (безопасный офлайн-режим)

По умолчанию панель запускается в режиме **офлайн / симуляции**: в сеть к провайдерам не ходит и бюджет не тратит.

```bash
python -m kya ui \
  --service-db path/to/service.sqlite \
  --monitor-db path/to/monitor.sqlite \
  --config ui.example.json
```

После запуска откройте в браузере: `http://127.0.0.1:8787`.

## Живой режим (`--live`)

1. Скопируйте `ui.example.json` в свой локальный конфиг вне Git (например, `ui.local.json`) и укажите адреса провайдеров и имена переменных окружения (`key_env`). Секретные ключи в JSON не хранятся.
2. Положите ключи в локальный `.env` (вне Git), например `REQUESTY_KEY`, `ROUTAPI_KEY`, `LINKMODEL_KEY`, `COMETAPI_KEY` и (опционально) бесплатный `OPENROUTER_API_KEY`.
3. Запустите локальный сервер с явным флагом `--live`:

```bash
python -m kya ui \
  --service-db local/service.sqlite \
  --monitor-db local/monitor.sqlite \
  --monitor-config local/monitor.json \
  --config local/ui.local.json \
  --env-file local/.env \
  --dubias-root path/to/dubias \
  --openrouter-latency \
  --live
```

### Как работают два процесса вместе
- **`python -m kya ui ...`** запускает веб-интерфейс и **один** фоновый воркер для `service.sqlite` (прогоняет `daily` и `weekly` по расписанию, когда оно не на паузе, а также ручные проверки по кнопке в UI).
- **`python -m kya monitor --config local/monitor.json --send --watch --db local/monitor.sqlite`** (в отдельном окне терминала) крутит регулярные легкие замеры `Uptime`, `Latency`, `Cache`, `Tokens`. Панель читает `monitor.sqlite` строго в режиме `read-only` и автоматически связывает цели с провайдерами по `monitor.json` или префиксу имени.

## Правила безопасности

- Сервер привязывается только к `127.0.0.1` / `localhost` и отклоняет не-loopback `Host` и `Origin`.
- Все изменяющие запросы (`POST`/`PUT`) защищены случайным сессионным CSRF-токеном (`X-KYA-CSRF`).
- API-ключи читаются только на сервере из переменных окружения / `--env-file` и никогда не передаются в браузер.
- Изменение списка целей через `/models` блокируется при наличии активной `RUNNING`-проверки и ставит расписание на паузу по правилам `service.py`.
