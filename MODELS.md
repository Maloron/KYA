# Матрица проверок KYA

Встроенная матрица содержит семь моделей и десять сочетаний модели с API. Строки `example` задают примерный план проверок. Дата в них условная. Доступность модели, цену и поддержку функций уточняйте для своего подключения.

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
python -m kya discover --catalog models.json --litellm snapshot.json --as-of 2025-12-01
python -m kya draft --catalog models.json --litellm snapshot.json --as-of 2025-12-01 --model gpt-4.1-mini --refresh --out candidate.json
python -m kya matrix --catalog models.json --diff candidate.json
```

`discover` показывает новые сочетания. По умолчанию `draft` сохраняет существующие строки и добавляет новые для выбранного ID. С `--refresh` он заменяет найденные строки целиком, включая ручные настройки. Более старые данные для существующей пары KYA отклоняет. Проверьте изменения и передайте одобренный файл через `--catalog`.
