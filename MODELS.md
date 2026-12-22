# Матрица проверок KYA

Встроенная матрица содержит 28 моделей и 43 сочетания модели с API. [Источники и оговорки](SOURCES.md) объясняют, почему наборы заданий у одной модели могут отличаться в Chat и Responses. Доступность модели, цену и фактическую поддержку функций проверяйте на своём подключении. [Как собрать эталон](BASELINES.md).

## Chat и Responses

С `--matrix` KYA выбирает задания по возможностям официального API. Параметр `--base-url` меняет адрес. Если шлюз дополнительно принимает Chat, включите проверку совместимости через `--gateway-chat`. Для команды `live` нужны `--api chat`, `--base-url` стороннего шлюза и `--matrix` либо `--catalog`.

**Флаг меняет только план KYA.** Запрос по-прежнему направляется на `/chat/completions`. Если нужен перевод в Responses, его настраивает оператор шлюза. Чтобы проверить перевод, отправьте один и тот же сценарий на закреплённый маршрут с переводом и без него, затем сверьте фактический путь каждой попытки. Прямой вызов `--api responses` полезен как отдельный контроль работы модели.

| Точный ID | Прямой Chat с матрицей | Что можно проверить отдельно |
|---|---|---|
| `gpt-5.3-codex`, `gpt-5.4-pro` | Все сценарии пропускаются с причиной `excluded/native_chat`. | Прямой Responses или Chat на шлюзе с `--gateway-chat`. |
| `gpt-6-astra` | Доступны текст, структурированные ответы, вложения и диалог. Задания с функциями получают `excluded/native_chat_tools`. | Функции через Responses или Chat на шлюзе с `--gateway-chat`. Отключение рассуждений исключено в обоих API. |
| `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-sol` | Для функций KYA передаёт `reasoning_effort=none` в каждом запросе, включая возврат результата. | То же задание без матрицы проверяет поведение по умолчанию. В Responses настройки функций остаются прежними. |

Все команды ниже показывают план без отправки. В первой команде вызовы предусмотрены только на шлюзе. Для прямого API выбранной модели используйте вторую команду. В двух последних строках сверяются планы с явным отключением рассуждений и без параметра.

```bash
python -m kya live --api chat --model gpt-5.4-pro --case tool.json --matrix --gateway-chat --base-url https://gateway.example/v1 --compare
python -m kya live --api responses --model gpt-5.4-pro --case tool.json --matrix
python -m kya live --api chat --model gpt-6-sol --case auto.json --base-url https://gateway.example/v1 --matrix
python -m kya live --api chat --model gpt-6-sol --case auto.json --base-url https://gateway.example/v1
```

В плане первой команды прямой Chat получит `SKIPPED`, а шлюз — `PLANNED`. После выполнения сравнения пропуск на одной стороне даст `NOT_COMPARABLE` в поле `comparison` у шлюза. Если у стороны нет ни одного задания, KYA не запрашивает её ключ и не добавляет для неё серию Dubias. Без `--matrix` и `--catalog` в `live` нет отбора по возможностям, в том числе при `--compare`.

### Сколько обращений планируется

В ячейках указаны число сценариев и верхняя граница запросов для одной стороны с профилем `extended`. Dubias выключен. Проверка с двумя ходами занимает одну строку отчёта, но требует до двух обращений. Показатели относятся к плану, даже если доступность модели ещё не проверяли.

| Модель | Прямой Chat | Chat шлюза с `--gateway-chat` | Responses |
|---|---:|---:|---:|
| `gpt-5.3-codex` | 0 / 0 | 25 / 37 | 25 / 37 |
| `gpt-5.4-pro` | 0 / 0 | 23 / 35 | 23 / 35 |
| `gpt-6-astra` | 15 / 19 | 25 / 37 | 25 / 37 |
| `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-sol` | 27 / 39 | 27 / 39 | 27 / 39 |

### Пример без сети и ключей

Первые две команды показывают планы для GPT-5.4 Pro с профилем `basic`. Для прямого Chat все шесть сценариев пропущены. Для Chat шлюза запланировано шесть сценариев и до восьми вызовов. Третья команда выполняет их на локальной заглушке.

```bash
python -m kya plan --target reference --api chat --model gpt-5.4-pro --profile basic --matrix
python -m kya plan --target gateway --api chat --model gpt-5.4-pro --profile basic --matrix --gateway-chat
python -m kya suite --api chat --model gpt-5.4-pro --profile basic --matrix --gateway-chat
```

Для Python используйте `Target("gateway", "chat", model, gateway_chat=True)` и передайте каталог при построении плана.

## Автоматический поиск изменений

Одна команда получает [открытый снимок LiteLLM](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json). Адрес фиксирован. Запрос не использует ключи и не запускает модели. Выполняйте команды из папки проекта. Для следующей проверки выберите новые имена файлов.

```bash
python -m kya sync --fetch --out candidate.json --json > review.json
python -m kya matrix --diff candidate.json --out additions.md
python -m kya live --api responses --model gpt-5.4-mini --catalog candidate.json --profile extended
```

Последняя команда только показывает план. Подставьте нужную модель и API. Файл `candidate.json` включает все существующие строки без изменений и новые пары. Файл `additions.md` показывает только добавления.

| Поле в `review.json` | Действие |
|---|---|
| `added` | Проверить ID, API, параметры и режимы по первоисточнику. Сопоставить со своим доступом. |
| `changed` | Разобрать противоречия по функциям. Действующие настройки сохранены. Отсутствие флага во внешнем источнике не отменяет ручное решение. |
| `missing` | Проверить переименование, прекращение поддержки или изменение фильтра. Строка остаётся активной до решения оператора. Отсутствие `gateway_only` в снимке нативных API ожидаемо и сюда не попадает. |
| `rejected` | Счётчики исключённых записей, включая устаревшие модели, известные перенаправления, специализированные и несовместимые API. |
| `changes_sha256` | Сравнить с прошлым отчётом, чтобы не повторять оповещение из-за цены или даты. `snapshot_sha256` относится ко всему снимку. |

В [GitHub Actions](.github/workflows/model-catalog.yml) после включения файла в основную ветку проверка запланирована на понедельник, 04:17 UTC. Есть и ручной запуск. В артефакте `model-catalog-review` три указанных файла доступны 14 дней. Задание использует только чтение репозитория и не публикует правки. Установка только из ZIP или wheel не создаёт расписания. Локально ту же команду можно запускать по расписанию с уникальными именами выходных файлов.

На ревью сверяйте точные пары. Список доступных аккаунту моделей можно проверить в [OpenAI](https://developers.openai.com/api/reference/resources/models/methods/list/), [Claude](https://platform.claude.com/docs/en/api/models/list) и [Gemini](https://aistudio.google.com/api-reference/models). KYA не опрашивает эти ресурсы автоматически. Изменения появятся в черновике после попадания в LiteLLM. Если модель вышла раньше, добавьте её вручную. Не переносите возможности с соседнего ID. Сохраните одобренные строки в собственном каталоге и передавайте `--catalog` в последующие запуски, включая `sync`.

## Как изменить план

Сохраните копию матрицы в новый файл. Команды работают локально.

```bash
python -m kya matrix --json --out models.json
python -m kya matrix --catalog models.json
```

Для новой модели скопируйте одну строку массива `models` и заполните поля.

| Поле | Что указать |
|---|---|
| `id`, `api` | Точный ID и один из вариантов `messages`, `chat`, `responses`, `gemini`. Для каждого API нужна своя строка. |
| `source`, `as_of` | Короткое имя источника и дату в формате `ГГГГ-ММ-ДД`. Эти поля видны в отчёте. |
| `check`, `exclude` | Выбранные и исключённые функции. В `check` обязателен `text`. Добавьте `stream` для SSE. Функции без отметки остаются неизвестными. |
| `mode` | Режим рассуждений. Для Chat и Responses можно выбрать `effort`, для Messages — `budget` или `adaptive`, для Gemini — `budget`, `level` или `level_high`. Значение `none` пропускает проверки рассуждений. |
| `chat_policy` | Необязательное поле для Chat. `gateway_only` оставляет всю строку для проверки шлюза, `gateway_tools` ограничивает только задания с функциями. `tools_effort_none` задаёт явный `reasoning_effort=none` для заданий с функциями и требует `reasoning_off` в `check`. |

Для вызова инструментов нужны `tools` и `choice`, для принудительного вызова дополнительно нужен `forced`. Флаг `reasoning_off` требует `reasoning` и совместимого режима. Точные имена всех флагов перечислены в `FEATURES` в [catalog.py](kya/catalog.py).

Проверьте отличия от встроенной матрицы и план вызовов. Неизвестные сочетания модели и API получают `SKIPPED` без вызова адаптера.

```bash
python -m kya matrix --diff models.json
python -m kya plan --catalog models.json --api chat --model gpt-4.1-mini --target example --profile extended
```

## Как обновить матрицу из LiteLLM

Подготовьте локальный файл `snapshot.json` со словарём моделей. Замените дату в командах на дату своего снимка. Если файл уже содержит поля `fetched` и `data`, опустите `--as-of`.

```bash
python -m kya sync --catalog models.json --litellm snapshot.json --as-of 2026-12-22 --out offline.json
python -m kya discover --catalog models.json --litellm snapshot.json --as-of 2026-12-22
python -m kya draft --catalog models.json --litellm snapshot.json --as-of 2026-12-22 --model gpt-5.4-mini --refresh --out selected.json
python -m kya matrix --catalog models.json --diff selected.json
```

`discover` показывает новые сочетания. По умолчанию `draft` сохраняет существующие строки и добавляет новые для выбранного ID. С `--refresh` он заменяет найденные строки целиком, включая ручные настройки. В частности, можно потерять `chat_policy`. Перед применением проверьте это поле через `matrix --diff`. Команда `sync` сохраняет действующие правила и готовит предложения отдельно. Более старые данные для существующей пары KYA отклоняет. Передайте одобренный файл через `--catalog`.
