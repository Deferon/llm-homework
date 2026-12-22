# Гибридный поиск и реранжирование

**ДЗ 3Б** · Базы данных и RAG · **Практика № 2** · Ноутбук № 2 в задании

[Выполненный ноутбук](solution.ipynb) · [Отчёт](Отчёт.md) · [Анализ](analysis.py) · [Среда](../../ENVIRONMENT.md) · [Все работы](../../README.md)

Сравнение эмбеддеров и двух реранкеров на одном корпусе. Измерены качество поиска и задержки.

## Как повторить

Для Qwen3 нужен LM Studio. Локальный кеш Hugging Face должен содержать intfloat/multilingual-e5-base, sentence-transformers/all-MiniLM-L6-v2 и BAAI/bge-reranker-v2-m3 в safetensors. Файлы cross-encoder/ms-marco-MiniLM-L-6-v2 находятся в work/reranker. Корпус синтетический, все вопросы и ключи лежат в корпус.json.

На этом компьютере используются изолированные окружения Python 3.12. Корень стенда — %LOCALAPPDATA%\NetologyIBYM, каталог work находится внутри него. Списки версий установленных библиотек сохранены в requirements*.txt. Список без суффикса соответствует окружению models. Повторные запуски могут обновить журналы, поэтому для сравнения удобно взять копию решения.

Для пересчёта таблиц по сохранённым данным достаточно Python 3.12 и команды из папки решения.

~~~powershell
py -3.12 -X utf8 analysis.py
~~~

Для новых измерений потребуются модели и команды ниже. Сначала подготовьте серверы по инструкции ENVIRONMENT.md в корне репозитория.

~~~powershell
$base = Join-Path $env:LOCALAPPDATA 'NetologyIBYM'
& "$base\models\Scripts\python.exe" -X utf8 -B main.py
py -3.12 -X utf8 analysis.py
~~~
