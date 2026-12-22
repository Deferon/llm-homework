# Промпты и JSON Schema

**ДЗ 1А** · Работа с LLM · **Практика № 1** · Ноутбук № 1 в задании

[Выполненный ноутбук](solution.ipynb) · [Отчёт](Отчёт.md) · [Анализ](analysis.py) · [Среда](../../ENVIRONMENT.md) · [Все работы](../../README.md)

Проверка формата ответов, приоритета инструкций и обработки ошибок. В разделе 7 сопоставлены GigaChat и модели OpenRouter.

## Как повторить

Разделы 1–6 посвящены локальным опытам. В разделе 7 разобраны реальные запросы к OpenRouter и GigaChat по заданиям 6 и 7. Запуск ноутбука и analysis.py читает сохранённые результаты без обращения к сервисам.

На этом компьютере используются изолированные окружения Python 3.12. Корень стенда — %LOCALAPPDATA%\NetologyIBYM, каталог work находится внутри него. Списки версий установленных библиотек сохранены в requirements*.txt. Список без суффикса соответствует окружению hw. Повторные запуски могут обновить журналы, поэтому для сравнения удобно взять копию решения.

Для пересчёта таблиц по сохранённым данным достаточно Python 3.12 и команды из папки решения.

~~~powershell
py -3.12 -X utf8 analysis.py
~~~

### Локальные измерения

Нужны Qwen3 14B в LM Studio и токенизатор Qwen/Qwen2.5-0.5B-Instruct в work/tokenizer.json. Подготовка описана в ENVIRONMENT.md в корне репозитория. Переменную RUN_CLOUD оставьте незаданной.

~~~powershell
$base = Join-Path $env:LOCALAPPDATA 'NetologyIBYM'
& "$base\hw\Scripts\python.exe" -X utf8 -B main.py
& "$base\hw\Scripts\python.exe" -X utf8 -B check.py
py -3.12 -X utf8 analysis.py
~~~

### Проверка провайдеров

Команды ниже вызывают внешние API и расходуют квоту. Для них не требуется локальная модель. Каждый скрипт запрашивает ключ скрытым вводом в терминале, если его нет в окружении. Для OpenRouter используется OPENROUTER_API_KEY, для GigaChat физлица — GIGACHAT_CREDENTIALS или временный GIGACHAT_ACCESS_TOKEN. Ключи в файлы не записываются.

~~~powershell
$base = Join-Path $env:LOCALAPPDATA 'NetologyIBYM'
& "$base\hw\Scripts\python.exe" -X utf8 -B cloud_test.py openrouter
& "$base\hw\Scripts\python.exe" -X utf8 -B cloud_test.py openrouter --max-tokens 4096
& "$base\hw\Scripts\python.exe" -X utf8 -B cloud_test.py gigachat
py -3.12 -X utf8 analysis.py
~~~

Для первой серии OpenRouter выбраны Liquid, Gemma и Nemotron с суффиксом `:free` и нулевым ценовым пределом. В контрольной серии повторяются Liquid и Nemotron. Список можно задать в OPENROUTER_MODELS через запятую. У GigaChat используются GigaChat-2 и GigaChat-2-Pro. Параметр `--resume` добавляет к прежней серии только недостающие модели. Историческая ошибка имени GigaChat при новом запуске не воспроизводится.

GigaChat требует TLS-сертификаты Минцифры. Скрипт загружает их по [инструкции разработчика](https://developers.sber.ru/docs/ru/gigachat/certificates), сверяет отпечатки SHA-256 и использует только для запросов к GigaChat. Системное хранилище не меняется. При плановой смене сертификатов нужно проверить и обновить отпечатки в providers.py.

При новых замерах сохраните исходные журналы отдельно. После пересчёта таблиц сверьте текст выводов с новыми результатами.
