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


r=lines('опыты.jsonl')
export=read('наблюдения.json')
assert len(export)==len(r)==111 and all(x['session_id']=='support-ibym' for x in export)
def choose(group,version=None):return [x for x in r if x['group']==group and (not version or x['version']==version)]
def stats(tag,rows):
    return [tag,len(rows),sum(x['exact'] for x in rows),mean(len(x['answer']) for x in rows),mean(x['seconds'] for x in rows),mean(x['tokens']['total_tokens'] for x in rows),mean(x['rating'] for x in rows)]
comparison=table(['Серия','N','Верно¹','Символы','Время, с','Токены','Балл²'],[stats('Базовая',choose('baseline'))]+[stats(v,choose('versions',v)) for v in ('v1','v2','v3')]+[stats(v,choose(v)) for v in ('A','B')])
a,b=choose('A'),choose('B')
assert [x['q'] for x in a]==[x['q'] for x in b]
diff=[x['rating']-y['rating'] for x,y in zip(b,a)]
wins=sum(x>0 for x in diff)
loss=sum(x<0 for x in diff)
n=wins+loss
prob=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,loss)+1))/2**n)
parameter=[]
for t in (.2,.7,1):
    for limit in (12,48):
        for style in ('нейтральное','образное'):
            batch=[x for x in choose('parameters') if x['request']['temperature']==t and x['request']['max_tokens']==limit and style in x['request']['messages'][0]['content']]
            parameter.append([t,limit,style,len(set(x['answer'] for x in batch)),mean(x['seconds'] for x in batch),mean(len(x['answer']) for x in batch),sum(x['stop']=='length' for x in batch)])
params=table(['T','Лимит','Стиль','Разных из 3','Среднее, с','Символы','Обрыв'],parameter)
q=sorted(x['seconds'] for x in choose('parameters'))
ev=read('эксперимент.json')
evaluation=table(['Обращение','Эталон','Ответ','Точно','Судья'],[[a['q'],a['target'],b['output'],b['metrics']['exact'],b['metrics']['meaning']] for a,b in zip(choose('evaluation'),ev)])
report(f"""# Как меняется качество маршрутизации обращений

## Трассы и версии

Локальный Langfuse в Docker, модель Qwen3 14B. Из API прочитаны все {len(export)} наблюдений типа GENERATION. Поля включают идентификатор трассы, вход, выход, длительность, токены, пользователя learner-synthetic и сессию support-ibym. Теги отделяют baseline, версии и варианты A/B. В эксперименте вызовы классификатора и судьи связаны одной трассой. Проверка выполнена через API, визуальная сверка в кабинете не проводилась.

Реестр Prompt Management содержит три версии support-ibym. В v1 задача сформулирована свободно. В v2 введены три допустимые категории и требование одного слова. В v3 правила перенесены в системное сообщение и уточнено правило про чек. Версии повторно прочитаны через API перед запуском. Каждый столбец времени и длины содержит среднее.

{comparison}

¹ Здесь совпадение проверяется после удаления конечной точки, пробелов и приведения к нижнему регистру. В experiment отдельно измеряется строгое посимвольное совпадение.

² Автоматическая оценка по шкале от 1 до 5. Точная метка получает 5, верное слово в длинном ответе — 3, остальное — 1. Реальные оценки пользователей не собирались.

На пяти одинаковых запросах лучше всего сработала v2. Например, на запрос про код входа v1 написала пояснение вместо метки. Такой ответ может быть понятен человеку, но его нельзя подать в маршрутизатор без обработки.

## Парный A/B-тест

15 пар, порядок A и B в каждой случайный с seed 44. Вариант A использует v1, B использует v3. У B {wins} побед, {loss} поражений и {15-n} равных оценок. Двусторонний точный критерий знаков без ничьих даёт p = {prob:.5f}. Выбор B предпочтителен по автоматической шкале. Пять запросов повторены, поэтому наблюдения зависимы. Этот результат описывает пилот, для решения о внедрении нужны независимые пользователи и ручные оценки.

## Температура, длина и инструкция

База для классификации — T 0, top_p 0,9, лимит 28. Для названий и слоганов проверены 12 комбинаций, в каждой три seed. Различие полных текстов служит приближённой мерой вариативности.

{params}

Медиана задержки {st.median(q):.3f} с, p95 {q[math.ceil(.95*len(q))-1]:.3f} с. Самый быстрый режим по среднему — T {min(parameter,key=lambda x:x[4])[0]}, лимит {min(parameter,key=lambda x:x[4])[1]}. Среди длинных генераций наименьшее разнообразие у T {min([x for x in parameter if x[1]==48],key=lambda x:(x[3],x[0]))[0]}, наибольшее у T {max([x for x in parameter if x[1]==48],key=lambda x:(x[3],x[0]))[0]}. Для выбора названия важен законченный слоган. Оборванную строку нельзя считать успешным быстрым ответом.

## Оценка на датасете

Десять обращений. Метрика exact сравнивает строки буквально, meaning просит LLM оценить эквивалентность. В Langfuse run_experiment среднее exact равно {mean(x['metrics']['exact'] for x in ev)}, среднее meaning равно {mean(x['metrics']['meaning'] for x in ev)}.

{evaluation}

Проблемная трасса {ev[-1]['trace']}. В сообщении «Не смог войти после оплаты» основная проблема — вход, модель зацепилась за оплату. В следующей версии добавлю контрпример про событие перед ошибкой. Для «Нужно сменить логин» словарь меток нарушен. Для ответов «Доставка» достаточно нормализовать регистр. Судья дважды отклонил точное слово «вход», поэтому перед обращением к нему стоит сравнивать строки кодом и проверить оценщика на размеченных парах.
""")
