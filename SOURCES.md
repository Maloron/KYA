# Источники и границы матрицы KYA

На 24 декабря 2026 года в [каталоге](kya/models.json) 28 идентификаторов моделей и 43 сочетания модели и API. Поле `source` указывает на один из разделов ниже. `as_of` — дата сверки источников. Доступ конкретного аккаунта и поведение стороннего шлюза требуют отдельной проверки.

В `check` перечислены проверки, которые имеет смысл запустить. Например, поддержка параллельных вызовов позволяет проверить две функции за ход, но модель может выбрать одну. В `exclude` попадают несовместимые с текущим запросом сценарии. Если отметки нет в обоих списках, вопрос остаётся открытым. Результат `SKIPPED` ничего не говорит об успехе или ошибке поставщика.

## Claude · `anthropic-docs`

[Каталог моделей](https://platform.claude.com/docs/en/models/overview) и [режимы thinking](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) определяют план для Messages.

- [Haiku 4.5](https://platform.claude.com/docs/en/models/haiku-4-5/overview) использует бюджет токенов. Для Haiku 5.5, Opus и Sonnet 4.6 выбран адаптивный режим. Проверка отключения отправляет именно `thinking.type=disabled`.
- У Opus и Sonnet 5.5 и 5.6, а также Fable 5.2 исключены [принудительный вызов инструментов](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use) и [полное отключение рассуждений](https://platform.claude.com/docs/en/build-with-claude/thinking/turn-off). Для [Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview) параметр `between_tools` допускает рассуждения между вызовами. Для [Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview) адаптивные рассуждения всегда включены.
- У этих пяти моделей в плане остаются `auto.json` и `no_tool`. В `parallel.json` и `parallel.sse` KYA [оставляет выбор за моделью](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#alternatives-to-forced-tool-use) через `tool_choice.type=auto` и просит вызвать две функции за один ход. При включённой матрице `tool`, `required` и `refs` пропускаются.
- [PDF](https://platform.claude.com/docs/en/build-with-claude/pdf-support) и [ответы по схеме](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) проверяются отдельно. На моделях после 5.5 действуют другие гарантии соответствия схеме. Для ссылок внутри аргументов инструмента `refs` оставлен без отметки до проверки конкретного API.

## GPT · `openai-docs`

У каждой модели две строки, для Chat Completions и Responses. В карточках моделей указаны допустимые типы входных данных и уровни рассуждений.

| Модель | Как KYA выбирает проверки |
|---|---|
| [GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1), [4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini) | Пропускаем управление рассуждениями. |
| [GPT-5.3 Codex](https://developers.openai.com/api/docs/models/gpt-5.3-codex), [5.4 Pro](https://developers.openai.com/api/docs/models/gpt-5.4-pro) | У официального API выбираем Responses. Строка Chat предназначена только для проверки шлюза. У Pro исключены `structured` и `reasoning_off`. У Codex `reasoning_off` оставлен без отметки до подтверждения. |
| [GPT-5.4](https://developers.openai.com/api/docs/models/gpt-5.4), [5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini), [5.5](https://developers.openai.com/api/docs/models/gpt-5.5) | Проверяем `medium` и `none`. |
| [GPT-5.6 Sol](https://developers.openai.com/api/docs/models/gpt-5.6-sol), [5.6 Terra](https://developers.openai.com/api/docs/models/gpt-5.6-terra), [6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol) | В Chat с функциями явно передаём `reasoning_effort=none`. Без параметра действует `medium`. |
| [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra) | Режим `none` недоступен. Для функций выбираем Responses. Chat с функциями проверяем отдельно на шлюзе. |
| [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna), [6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) | Оба режима доступны. Инструменты проверяем через Responses. |
| [GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol), [6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | Проверяем `medium`, исключаем `none`. Инструменты проверяем через Responses. |

Учитываем [ограничения OpenAI на функции в Chat](https://developers.openai.com/api/docs/guides/migrate-to-responses). Для GPT-5.4 и 5.4 mini по умолчанию действует `none`, для GPT-5.5 и GPT-6 Luna — `medium`. Для последних двух моделей матрица по-прежнему пропускает задания с функциями в режиме по умолчанию. GPT-6.1 Terra требует Responses, а GPT-6.2 Sol и GPT-6.3 Astra не поддерживают `none`.

Для шести добавленных GPT перечень проб также учитывает [снимок LiteLLM](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json) от 22 декабря, включая ограничения Pro, и отказы официального API при проверке Chat. Общая отметка поддержки функций в снимке не подтверждает совместимость каждого сочетания параметров. Успех задания с явным `none` или конвертацию на конкретном шлюзе нужно проверять отдельно. [Примеры планов](MODELS.md#chat-и-responses).

Для моделей с изображениями включён [ввод PDF](https://developers.openai.com/api/docs/guides/file-inputs). Основание для тестов инструментов со ссылками — [схемы функций](https://developers.openai.com/api/docs/guides/function-calling) и [локальные определения JSON Schema](https://developers.openai.com/api/docs/guides/structured-outputs). Тест `refs` проверяет один конкретный пример с `$defs` и `$ref`.

## Gemini · `google-docs`

KYA отправляет запросы через [generateContent и streamGenerateContent](https://aistudio.google.com/api-reference/generate-content). Для [3.5 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite), [3.6 Flash](https://aistudio.google.com/docs/models/gemini-3.6-flash), [3.8 Flash](https://aistudio.google.com/docs/models/gemini-3.8-flash) и [4 Carbon](https://aistudio.google.com/docs/models/gemini-4-carbon) выбран [уровень MEDIUM](https://aistudio.google.com/docs/thinking?generate-content=true#thinking-levels). Даже доступный у части моделей уровень `minimal` не гарантирует нулевых рассуждений. Проверка полного отключения исключена.

Поддержку [функций и их схем](https://aistudio.google.com/docs/function-calling?generate-content=true) и [структурированных ответов](https://aistudio.google.com/docs/structured-output?generate-content=true) проверяем независимо. Для OpenAI-совместимого Chat это отдельная пара с API.

## Перед обновлением

- [Google](https://aistudio.google.com/docs/deprecations) перенаправляет `gemini-2.5-flash` на `gemini-3.5-flash-lite`, `gemini-2.5-pro` и `gemini-3.7-flash` на `gemini-3.8-flash`, а `gemini-3.5-flash` на `gemini-3.6-flash`. Исходные имена исключены из встроенного каталога. Успешный ответ по старому имени не подтверждает прежнюю модель.
- [Anthropic](https://platform.claude.com/docs/en/about-claude/model-deprecations) завершила поддержку Sonnet 4.5 в собственном API 30 ноября 2026 года. [OpenAI](https://developers.openai.com/api/docs/deprecations) отключила o4-mini 23 октября 2026 года. Для GPT-4.1 и 4.1 mini отключение запланировано на 14 января 2027 года.
- Сверьте дату, точный ID, интерфейс и известные исключения. Проверьте [изменения плана](MODELS.md) до платного прогона. Для воспроизводимости по возможности фиксируйте версию модели, которую фактически обслужил поставщик.
