# Среда экспериментов

[Все разделы](README.md) · [Зачётный проект](https://github.com/Deferon/semester-agent)

Для пересчёта итоговых таблиц достаточно Python 3.12 и сохранённых журналов. Инструкции ниже относятся к сбору новых результатов в Windows. Веса, исполняемые файлы и токены доступа устанавливаются отдельно. Команды для каждого опыта находятся в соответствующем README.md.

## Стенд Windows

Все скрипты рассчитаны на Python 3.12. Окружения хранятся в %LOCALAPPDATA%\NetologyIBYM. Веса и исполняемые файлы находятся в work внутри этого каталога и в локальных каталогах моделей. Они не дублируются в папках курса. Файл requirements.txt фиксирует основное окружение каждой работы. Если у части есть второй набор зависимостей, его имя указано в README.md. Отдельные окружения нужны из-за разных требований к NumPy, Transformers и средствам оценки.

| Окружение | Для чего используется |
| --- | --- |
| hw | Основные эксперименты, LangChain, FastMCP, базы, Langfuse |
| models | Transformers, плотный поиск и реранжирование |
| unstr | Сравнительный запуск Unstructured |
| guard | LLM Guard |
| gisk | Giskard |
| ragas | Метрики Ragas 0.4.4, Dataset, Pandas и Parquet |
| opt | DSPy GEPA и контрольные измерения |

## Серверы для новых запросов

Порт 1234 используется Qwen3 14B в LM Studio. Если модель уже доступна под именем ibym-agent, повторная загрузка не нужна. Команда lms ps показывает активные модели. На этом компьютере веса уже есть.

~~~powershell
lms server start --bind 127.0.0.1 --port 1234
lms load qwen/qwen3-14b --identifier ibym-agent --context-length 8192 --parallel 1 --ttl 1800 -y
~~~

Порт 8896 нужен для сравнения провайдеров, Giskard и GEPA. В отдельном окне PowerShell запустите малую модель и оставьте окно открытым до завершения опыта.

~~~powershell
$work = Join-Path $env:LOCALAPPDATA 'NetologyIBYM\work'
& "$work\llama\llama-server.exe" -m "$work\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf" --host 127.0.0.1 --port 8896 -ngl 99 -np 4 -c 16384 --alias hw-small --no-webui
~~~

Для остановки малого сервера нажмите Ctrl+C. Во время сравнения движков автоматически запускаются и останавливаются отдельные процессы на портах 8897 и 11485. Если нужен только пересчёт таблиц, ни один из этих серверов запускать не требуется.

## Источники весов и инструментов

- [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) и [GGUF для сравнения квантизации](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF)
- [llama.cpp b13432](https://github.com/ggml-org/llama.cpp/releases/tag/b13432) и [Ollama v0.40.23](https://github.com/ollama/ollama/releases/tag/v0.40.23)
- [E5](https://huggingface.co/intfloat/multilingual-e5-base), [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [MiniLM Cross-Encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) и [BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [90 задач AIME](https://huggingface.co/datasets/AI-MO/aimo-validation-aime) и [30 задач AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025)


## Особенности повторного запуска

- Журналы получены 17–22 декабря 2026 года. При повторном обращении к моделям или внешним сервисам ответы и задержки могут измениться. Сохраните исходные результаты перед повторным запуском.
- Для мониторинга и загрузки набора Ragas нужен собственный локальный Langfuse на порту 3086. Ключи задаются переменными LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY. Для анализа сохранённых результатов подключение не требуется.
- Для генерации Qwen4 в [опыте Ragas](03-rag/ragas/) используется сервер на порту 8784. [Параметры запуска Qwen4](https://github.com/Deferon/semester-agent#запуск-в-docker) приведены в зачётном проекте.
- Внешние эксперименты с GigaChat и OpenRouter запускаются отдельными командами. Они требуют собственные ключи и могут расходовать квоты. При работе с API используйте только разрешённые для передачи тексты.
