"""Пересчитать таблицы из сохранённых журналов без обращения к модели."""
from pathlib import Path
import json,re,math,statistics as st
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))
def lines(name):return [json.loads(x) for x in (ROOT/name).read_text(encoding='utf-8').splitlines() if x.strip()]
def table(cols,rows):
    return '\n'.join('| '+' | '.join(str(x).replace('|','∣').replace('\n',' ') for x in row)+' |'
                        for row in [cols,['---']*len(cols),*rows])
def mean(values):return round(st.mean(values),3)
def report(text):
    (ROOT/'Отчёт.md').write_text(text.strip()+'\n',encoding='utf-8')
    print(text.strip()[:90])


engines=['Transformers','GPU','Ollama','LMStudio']
labels=['Transformers · CPU FP32','llama.cpp · Vulkan','Ollama · CUDA','LM Studio']
def rows(name):return read(name+'.json')
table_rows=[]
for label,name in zip(labels,engines):
    a=rows(name)
    x=a['runs']
    table_rows.append([label,round(a['load'],2),mean(v['ttft'] for v in x),mean(v['seconds'] for v in x),mean(v['tps'] for v in x),mean(v['seconds'] for v in x[1:])])
compare=table(['Среда','Старт, с','TTFT, с','Всего, с','Токенов/с','Повторы 2–3, с'],table_rows)
quant=[]
for name in ['Q4_K_M','Q5_K_M','Q8_0']:
    a=rows(name)
    quant.append([name,round(a['bytes']/2**20,1),a['load'],a['rss_MiB'],mean(v['tps'] for v in a['runs']),a['long']['prompt_tokens'],a['long']['seconds']])
quantization=table(['Формат','MiB','Старт, с','RSS, MiB','Токенов/с','Длинный вход','Ответ, с'],quant)
device=[]
for name in ('CPU','GPU'):
    a=rows(name)
    device.append([name,a['cpu_percent'],a['rss_MiB'],a['vram_delta_MiB'],mean(x['ttft'] for x in a['runs']),mean(x['tps'] for x in a['runs']),mean(x['seconds'] for x in a['sequential']),mean(x['seconds'] for x in a['parallel']),round(a['wall'],3)])
pressure=table(['Режим','CPU, %','RSS, MiB','Δ VRAM, MiB','TTFT, с','Токенов/с','10 по одному, с','5 вместе, с','Вся пачка, с'],device)
sizes=[]
for name,size in zip(['Q4_K_M','8B','14B'],[.5,8,14]):
    a=rows(name)
    sizes.append([size,a['load'],a['rss_MiB'],mean(x['tps'] for x in a['runs']),a['tasks'][0]['text'][:16],a['tasks'][1]['text']])
scale=table(['Млрд параметров','Старт, с','RSS, MiB','Токенов/с','Логика','Арифметика'],sizes)
charts=[]
for label,col in [('Скорость, токенов/с',3),('Память, MiB',2)]:
    charts.append(label+'\n\n'+'\n'.join(f"    {a[0]:4}B  {'█'*max(1,round(a[col]*30/max(x[col] for x in sizes)))} {a[col]}" for a in sizes))
bar='\n\n'.join(charts)
report(f"""# Локальные модели. Измерения на одном компьютере

## Четыре среды

Базовая модель Qwen2.5 0.5B Instruct. Короткий промпт занимает 200 токенов до оформления чата, в каждой среде получено 233 входных токена с шаблоном. Три повтора с температурой 0 и лимитом 72. Время в таблице измерено на клиенте до первого непустого фрагмента и до конца ответа. Скорость после первого фрагмента усреднена по трём ответам. В Transformers используется отметка первого выходного токена. Включение кэша и разные форматы весов мешают изолировать эффект самой программы.

{compare}

Размер файла Transformers — {round(rows('Transformers')['bytes']/2**20,1)} MiB. В трёх остальных случаях использован один файл Q4_K_M размером {quant[0][1]} MiB. Загрузка и распаковка сборок llama.cpp и Ollama заняли около 28,2 и 429,3 с. Время получения весов в формате safetensors — 320,8 с, файла Q4 — 106,3 с. Отдельный таймер установки Python-пакетов не запускался. LM Studio была установлена до опыта. Столбец «Старт» для неё отражает загрузку весов, для Ollama также создание модели из Modelfile, для llama.cpp запуск сервера, для Python чтение модели и токенизатора.

Все три HTTP-сервера ответили через /v1/chat/completions. Transformers проверен через Python API. Время первого вызова Ollama составило {rows('Ollama')['runs'][0]['seconds']} с. После прогрева длительность оказалась меньше 0,1 с. Поэтому для интерактивного прототипа удобна LM Studio. Для управляемого сервера рассмотрел бы llama.cpp, где явно задаются потоки, слоты и выгрузка на GPU. Ollama удобна для повторяемого импорта и запуска, Transformers — для изменения самой модели, но требует больше кода и памяти. Серверный выбор нужно перепроверить под реальной нагрузкой.

## Квантизация в llama.cpp

Все три запуска на CPU, шесть потоков. Источник весов bartowski/Qwen2.5-0.5B-Instruct-GGUF.

{quantization}

В задаче «Вера выше Иры, Ира выше Лены» правильный ответ Лена. Q4 ответила «Ира», Q5 и Q8 не решили задачу. Все написали корректное выражение x ** 2, добавив ненужные пояснения. В пересказе Q5 сохранила оба дня недели и причину переноса, Q4 добавила закрытие зала, Q8 исказила смысл. Для этой выборки Q5 даёт разумный компромисс. Выигрыш Q8 по качеству здесь не наблюдается.

## Нагрузка на CPU и GPU

Один файл Q4, пять слотов, NVIDIA GeForce RTX 5070 Ti. CPU указан как доля общей мощности по процессу. RSS — снимок занимаемой оперативной памяти после короткой серии. VRAM — изменение общего счётчика nvidia-smi, включающего другие приложения. В двух столбцах нагрузки среднее время на запрос. Последний столбец показывает длительность всей параллельной серии.

{pressure}

GPU ускорил последовательную генерацию. В этой попытке пять одновременных запросов привели к большой задержке, поэтому для коротких запросов я ограничил бы параллелизм и отдельно замерил очередь. Первый CPU-запрос тоже выбивается из остальных. Параллельно шли другие учебные эксперименты, результаты характеризуют этот запуск.

## Зависимость от размера

Все три модели проверены на CPU в Q4_K_M без переноса слоёв в VRAM. Выбраны Qwen2.5 0.5B, Qwen3 VL 8B Instruct в текстовом режиме и Qwen3 14B. Это разные версии семейства, сопоставление не доказывает причинную связь с числом параметров.

{scale}

{bar}

Обе крупные модели правильно указали Лену и 391, реализовали квадрат числа и связали attention с выделением значимых частей входа. Малая модель верно умножила числа и написала функцию, но дала расплывчатое объяснение внимания. На этих вопросах переход с 8B на 14B потребовал дополнительной памяти без видимого выигрыша по точности. Для этих четырёх заданий выбрал бы 8B.
""")
