"""Проверить выгрузку и воспроизвести итоговые таблицы без запуска сервисов."""
from pathlib import Path
import json,re,statistics as st
ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text('utf-8'))
def report(text):
    (ROOT/'Отчёт.md').write_text(text.strip()+'\n',encoding='utf-8')
    print(text.strip()[:90])
def table(cols,rows):
    return '\n'.join('| '+' | '.join(str(x).replace('|','∣').replace('\n',' ') for x in row)+' |'
                        for row in [cols,['---']*len(cols),*rows])
def mean(values):return round(st.mean(values),3)
def exact(answer,facts):
    return int(re.findall(r'Б\d+|\d+:\d+|\d+',answer)==facts)
rows=read('dataset.json')
raw=read('run-E5.json')+read('run-MiniLM.json')
receipt=read('langfuse.json')
other=read('qwen4.json')
judge=read('judgements.json')
assert len(rows)==len(raw)==len(other)==receipt['count']==36
assert receipt['verified'] and set(receipt['items'].values())=={r['id'] for r in rows}
assert len({r['question'] for r in rows})==6 and len(read('cases.json')['documents'])==8
cols=['faithfulness','answer_relevancy','context_precision','context_recall','search_ms','generation_ms']
for r,o,q in zip(rows,raw,other,strict=True):
    assert all(r[k]==v for k,v in o.items())
    assert all(r[k]==q[k] for k in ['id','question','contexts'])
    assert len(set(r['chunks']))==len(r['contexts'])==3
    assert all(r[k] for k in ('question','answer','ground_truth'))
    overlap=set(r['chunks']) & set(r['reference_chunks'])
    assert abs(r['context_recall']-len(overlap)/len(r['reference_chunks']))<1e-4
    assert abs(r['context_precision']-len(overlap)/3)<1e-4
    claims=judge[r['id']]['verdicts']['statements']
    assert abs(r['faithfulness']-st.mean(t['verdict'] for t in claims))<1e-4
    assert -1<=r['answer_relevancy']<=1 and all(r[k]>0 for k in cols[4:])
    r['qwen4']=q['answer']
    r['q4_ms']=q['generation_ms']
groups=[]
for enc in ('MiniLM','E5'):
    for size in (1,3,6):
        group=[r for r in rows if r['encoder']==enc and r['size']==size]
        assert sorted(r['case'] for r in group)==list(range(1,7))
        groups.append([enc,size,*[mean(r[k] for r in group) for k in cols],
                       sum(exact(r['answer'],r['facts']) for r in group)])
metrics=table(['Модель','Предл.','Faithfulness','Answer relevancy','Precision','Recall','Поиск, мс','Генерация, мс','Пара из 6'],groups)
qa=table(['Вопрос','Эталон','Фрагменты','Ответ Qwen3'],[[r['question'],r['ground_truth'],', '.join(r['chunks']),r['answer']] for r in rows if r['id'].startswith('E5-3-')])
comparison=table(['Генератор','Только нужные значения из 36','Генерация, мс'],[
    [label,sum(exact(r[k],r['facts']) for r in rows),mean(r[latency] for r in rows)]
    for label,k,latency in [('Qwen3 14B','answer','generation_ms'),('Qwen4 35B-A3B','qwen4','q4_ms')]])
report(f"""# Оценка RAG в Ragas

## 1. Датасет и генерация

Восемь небольших документов описывают вымышленный учебный стенд. У шести вопросов по два проверяемых значения. Например, у двух серверов различаются ограничения по токенам. Эталон написан заранее. На каждую конфигурацию приходится шесть запросов, всего 36 наблюдений. Во всех запусках берутся три лучших фрагмента по косинусному сходству. Qwen3 14B отвечает локально при температуре 0. Ни эталон, ни список нужных значений в запрос не входят.

{qa}

Все записи содержат question, contexts, answer и ground_truth. В score.py из них собраны Dataset и Pandas DataFrame, проверены размеры, ключи, пропуски и совпадение контекстов с оригиналами. Данные записаны в dataset.json и dataset.parquet. В локальном Langfuse создан набор {receipt['name']}. После загрузки через API сверены все {receipt['count']} записей. Вход содержит вопрос и контексты, expected_output содержит эталон, а metadata хранит ответ, параметры и метрики. Идентификаторы сохранены в langfuse.json.

## 2. Сравнение поиска

Модели intfloat/multilingual-e5-base и sentence-transformers/all-MiniLM-L6-v2 работают на CPU. MiniLM служит базовой моделью для сравнения на русском тексте. E5 получает префиксы query и passage. Один, три и шесть предложений без перекрытия дают соответственно 48, 16 и 8 фрагментов. Время поиска включает векторизацию вопроса и сортировку. Загрузка модели и построение индекса исключены. Генерация измеряется от отправки локального HTTP-запроса до полного ответа.

{metrics}

- **Faithfulness** показывает долю утверждений, которые судья счёл подтверждёнными текстом. Судья Qwen3 14B оценивает и утверждения об отсутствии данных. Оценка может быть высокой при неполном ответе.
- **Answer relevancy** измеряет среднее косинусное сходство E5 между исходным вопросом и тремя вопросами, восстановленными по одному ответу. Судья ошибочно помечал даже полные ответы как отказ. В этом числовом наборе отказ определён явно по слову «нет» при отсутствии цифр. Отказ получает 0. Исходные решения судьи сохранены.
- **Context precision и context recall** вычислены метриками Ragas IDBasedContextPrecision и IDBasedContextRecall. Эталонными считаются фрагменты нужного документа с искомыми значениями. Делим число совпавших идентификаторов на три для точности и на число эталонных фрагментов для полноты. В длинном фрагменте оба значения помещаются вместе, поэтому при фиксированном top-3 максимальная точность равна 1/3.
- **Пара** проверяет все числа, время и номера аудиторий в ответе по порядку. Лишнее число считается ошибкой. Эта дополнительная проверка не оценивает смысл пояснений.

Решения судьи получены отдельными русскоязычными запросами. Для первых двух метрик используются функции расчёта Ragas 0.4.4 с сохранёнными решениями судьи и векторами. Это адаптированный расчёт. Один и тот же генератор и судья могут повторять одни и те же ошибки.

**Выбор для этого набора — E5 и три предложения.** По одному предложению аудитория и время часто разъединяются, а фраза «Она начнётся» плохо находится по названию занятия. У E5 при переходе от одного предложения к трём полнота растёт с 0,75 до 1, а число полных ответов с 3 до 6. Целый документ тоже даёт 6 из 6, но удваивает число предложений в промпте. MiniLM быстрее на этапе поиска, однако при трёх и шести предложениях теряет документ о Сосне. Увеличение фрагмента помогает лишь тогда, когда сам документ найден.

## Дополнительная проверка на Qwen4

{comparison}

В compare_qwen.py Qwen4 получает те же 36 вопросов и контекстов без повторного поиска. Обе модели упомянули нужные пары в 26 ответах. В E5-1-3 Qwen4 добавила чужой лимит 2048 к верным значениям 8192 и 512. Строгая проверка засчитала 25 ответов Qwen4 и 26 ответов Qwen3. Четыре основные метрики выше относятся к Qwen3. Разные сборки llama.cpp, длины ответов, кэш и единственный прогон не позволяют переносить разницу в скорости на другие задачи.
""")
