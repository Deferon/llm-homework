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


dialogue=read('диалог.json')
rows=[]
for i,x in enumerate(dialogue,1):
    s=x['settings']
    used=[call['name'] for m in x['messages'] for call in m['calls']]
    rows.append([i,x['question'],s['style'],', '.join(x['events'][0].get('available',[])) or ', '.join(next(v['available'] for v in x['events'] if 'available' in v)),', '.join(used) or '—',x['decision'] or '—',x['messages'][-1]['text'].strip()])
assert len(dialogue)==6 and [x['decision'] for x in dialogue if x['interrupt']]==['нет','да']
assert not dialogue[3]['calendar'] and len(dialogue[-1]['calendar'])==1
result=table(['Ход','Вопрос','Стиль','Доступны','Вызовы','Решение','Ответ'],rows)
report(f"""# Тьютор с подтверждением бронирования

## Задача и состояние

Студент выбирает тему и длительность свободного блока. Тьютор подсказывает объём материала, бронирует время только после разрешения и сохраняет контекст следующего вопроса. Время записей берётся из учебного каталога. Календарь — локальный словарь на время работы процесса. Внешнему календарю команды не отправляются.

CustomState расширяет AgentState полями topic, minutes, style и allow_booking. В начале задана тема MCP и блок 45 минут. История messages и поля сохраняются InMemorySaver с thread_id class-5. В последующих запросах передаются только изменения. Вызов duration забирает тему из состояния через ToolRuntime, reserve получает от модели только день и читает тему с длительностью из памяти.

## Ход диалога

{result}

## Промпт, права и остановка

Декоратор @dynamic_prompt меняет инструкцию с одной строки на два пункта. На третьем ходу появилась рекомендация. Нумерацию модель выполнила не полностью. Поэтому формальные требования к ответу лучше проверять отдельной функцией. Полный текст каждого промпта, аргументы tool_calls и ответы инструментов записаны в диалог.json.

Обработчик @wrap_model_call до разрешения скрывает reserve. Во время бронирования @wrap_tool_call вызывает interrupt с днём, темой и длительностью. Программа возобновляется с помощью Command(resume=...). Воспроизведение использует два заранее заданных решения человека. В понедельник получен отказ, после которого календарь пуст. На вторник подтверждён один блок MCP на 45 минут. Модель неточно описала отказ как отключённую бронь, хотя обработчик правильно сохранил пустой календарь. Для подтверждения операции состояние календаря надёжнее текста ответа.

На последнем вопросе бронирование снова скрыто. Тьютор помнит тему и продолжительность. Можно улучшить ответ, передавая ему также запись из календаря для обязательного указания дня.
""")
