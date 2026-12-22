# Матрица проверок KYA

Встроенная матрица содержит 22 модели и 31 сочетание модели с API. [Источники и оговорки](SOURCES.md) объясняют, почему наборы заданий у одной модели могут отличаться в Chat и Responses. Доступность модели, цену и фактическую поддержку функций проверяйте на своём подключении. [Как собрать эталон](BASELINES.md).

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
| `missing` | Проверить переименование, прекращение поддержки или изменение фильтра. Строка остаётся активной до решения оператора. |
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

`discover` показывает новые сочетания. По умолчанию `draft` сохраняет существующие строки и добавляет новые для выбранного ID. С `--refresh` он заменяет найденные строки целиком, включая ручные настройки. Более старые данные для существующей пары KYA отклоняет. Проверьте изменения и передайте одобренный файл через `--catalog`.
