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


tools=read('инструменты.json')
tests=read('маршруты.json')
assert len(tests)==6 and tests[1]['state']['cached']
assert all(a['log'][-1]['node']=='stop' for a in tests[3:])
catalog=table(['Инструмент','Назначение','Проверка'],[[v['name'],v['description'],v['example']] for v in tools])
routes=table(['Ввод','Путь','Источник','Итог','Задержка узлов, мс'],[[row['state']['user_query'],' → '.join(e['node'] for e in row['log']),row['state'].get('selected','кэш' if row['state'].get('cached') else '—'),row['state']['answer'],round(sum(e['ms'] for e in row['log']),1)] for row in tests])
report(f"""# Маршрутизация запросов в LangGraph

## Проверка инструментов

Имена, аргументы и описания извлечены из зарегистрированных объектов LangChain. Локальная модель привязана к этому же списку через bind_tools. Погода запрашивается у Open-Meteo, поиск ограничен заголовками русской Википедии. Указанные время и температура относятся к моменту опыта.

{catalog}

## Что изменилось в графе

Узлы prepare, security, agent, validation, approval и final разделяют подготовку запроса, допуск, вызов, проверку результата и согласие. Новые узлы lookup и stop отвечают за кэш и раннее завершение. У stop есть прямое ребро в END. Структура получена методом get_graph().draw_mermaid() и сохранена в граф.mmd.

Пять функций обработки выполняются вокруг вызова. Декоратор logged фиксирует вход в каждый узел, длительность и результат. Prepare нормализует пробелы. Lookup проверяет сохранённые результаты. Agent расходует не более одного вызова и допускает только зарегистрированные имена. Final и stop записывают уведомление для интерфейса. Отдельная проверка отсекает потенциально опасные указания до вызова модели. На внешние сервисы передаются только параметры разрешённых инструментов.

## Контрольные примеры

{routes}

Второй запрос после нормализации совпал с первым и миновал модель. Указание выполнить команду остановилось до обращения к источникам. Нулевой бюджет завершил цепочку после validation. Отказ на последнем шаге сработал даже для ответа из кэша. В тесте решения пользователя задаёт сценарий, внешнего действия после одобрения нет.

Фильтр фраз показывает место проверки, но пропускает перефразировки. Для работы с реальными пользователями кэш нужно разделять по сессиям и ограничивать по времени, особенно для прогноза погоды.
""")
