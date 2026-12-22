# Оценка RAG в Ragas

**ДЗ 3В** · Базы данных и RAG · **Практика № 2** · Ноутбук № 3 в задании

[Выполненный ноутбук](solution.ipynb) · [Отчёт](Отчёт.md) · [Анализ](analysis.py) · [Среда](../../ENVIRONMENT.md) · [Все работы](../../README.md)

36 наблюдений, четыре метрики Ragas, сравнение размеров фрагментов, двух эмбеддеров и генерации Qwen3 и Qwen4.

## Как повторить

Для проверки отчёта достаточно Python 3.12 и сохранённых JSON в этой папке. Вызовов моделей и сетевых запросов нет.

~~~powershell
py -3.12 -X utf8 analysis.py
~~~

Для пересчёта метрик на существующих ответах используйте окружение ragas с requirements.txt. Файлы judgements.json и questions.npz содержат заключения локального судьи и векторы восстановленных вопросов. Вызов score.py проверяет Dataset и DataFrame, записывает dataset.json, dataset.parquet и metrics.csv. Используются внутренние методы зафиксированной версии Ragas 0.4.4. Смена версии может потребовать правок.

~~~powershell
$base = Join-Path $env:LOCALAPPDATA 'NetologyIBYM'
& "$base\ragas\Scripts\python.exe" -X utf8 score.py
~~~

Для нового прогона сделайте копию Python-файлов и cases.json в чистой папке. Готовые записи с тем же вопросом и контекстом используются повторно. В окружении models нужны requirements-models.txt и локальный кэш моделей intfloat/multilingual-e5-base и sentence-transformers/all-MiniLM-L6-v2. В окружении hw нужны requirements-hw.txt. Локальная генерация требует llama.cpp с поддержкой JSON Schema. Сначала запустите в отдельном окне Qwen3 14B.

~~~powershell
$base = Join-Path $env:LOCALAPPDATA 'NetologyIBYM'
$model = "$env:USERPROFILE\.lmstudio\models\lmstudio-community\Qwen3-14B-GGUF\Qwen3-14B-Q4_K_M.gguf"
& "$base\work\llama\llama-server.exe" -m $model --alias qwen3-14b -ngl 99 -c 12288 -np 2 --host 127.0.0.1 --port 8897 --reasoning off --jinja
~~~

Запустите цикл генерации, судью и подсчёт метрик из папки эксперимента.

~~~powershell
$env:HF_HUB_OFFLINE = '1'
& "$base\models\Scripts\python.exe" -X utf8 run.py
& "$base\models\Scripts\python.exe" -X utf8 judge.py
& "$base\ragas\Scripts\python.exe" -X utf8 score.py
~~~

Затем остановите тестовый сервер Qwen3, освободив видеопамять. Для дополнительного сравнения запустите Qwen4 35B-A3B с идентификатором ibym-qwen4 на порту 8784 по инструкции ENVIRONMENT.md в корне репозитория. Для локального Langfuse нужен работающий стенд по адресу http://127.0.0.1:3086 с переменными LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY или с локальной конфигурацией стенда в work/lf.env. upload_local.py обновляет только локальный набор ibym-rag-evaluation-36. Повторное чтение с сервера проверяет все вопросы, фрагменты, эталоны, ответы и метрики.

~~~powershell
& "$base\hw\Scripts\python.exe" -X utf8 compare_qwen.py
& "$base\hw\Scripts\python.exe" -X utf8 upload_local.py
py -3.12 -X utf8 analysis.py
~~~

Выводы в отчёте написаны по исходному запуску. При смене модели или корпуса проверьте их заново.
