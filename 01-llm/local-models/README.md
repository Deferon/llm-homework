# Локальные модели

**ДЗ 1Б** · Работа с LLM · **Практика № 1** · Ноутбук № 2 в задании

[Выполненный ноутбук](solution.ipynb) · [Отчёт](Отчёт.md) · [Анализ](analysis.py) · [Среда](../../ENVIRONMENT.md) · [Все работы](../../README.md)

Сравнение CPU и GPU, способов запуска, размеров моделей и уровней квантизации.

## Как повторить

Основной скрипт использует локальные llama.cpp, Ollama и LM Studio. Transformers работает в отдельном окружении models. В work лежат файл конфигурации, токенизатор и model.safetensors из Qwen/Qwen2.5-0.5B-Instruct, GGUF Q4_K_M, Q5_K_M и Q8_0 из bartowski/Qwen2.5-0.5B-Instruct-GGUF, llama/llama-server.exe и ollama/ollama.exe. В LM Studio импортирован тот же Q4. Для 8B и 14B используются локальные файлы из каталога lmstudio-community. Требуется NVIDIA с nvidia-smi. Скрипт пропускает готовые JSON. Для повторного замера скопируйте код в отдельную папку без результатов. Время первоначальной установки LM Studio и Python-пакетов неизвестно.

На этом компьютере используются изолированные окружения Python 3.12. Корень стенда — %LOCALAPPDATA%\NetologyIBYM, каталог work находится внутри него. Списки версий установленных библиотек сохранены в requirements*.txt. Список без суффикса соответствует окружению hw. Повторные запуски могут обновить журналы, поэтому для сравнения удобно взять копию решения.

Для пересчёта таблиц по сохранённым данным достаточно Python 3.12 и команды из папки решения.

~~~powershell
py -3.12 -X utf8 analysis.py
~~~

Для новых измерений потребуются модели и команды ниже. Сначала подготовьте серверы по инструкции ENVIRONMENT.md в корне репозитория.

~~~powershell
$base = Join-Path $env:LOCALAPPDATA 'NetologyIBYM'
& "$base\hw\Scripts\python.exe" -X utf8 -B main.py
& "$base\models\Scripts\python.exe" -X utf8 -B transformer.py
py -3.12 -X utf8 analysis.py
~~~
