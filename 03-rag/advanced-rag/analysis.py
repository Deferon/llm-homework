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


r=read('ответы.json')
assert len(r)==80
groups={label:[x for x in r if x['config']==label] for label in dict.fromkeys(x['config'] for x in r)}
rows=[]
for label,values in groups.items():
    mrr=mean((1/(x['order'].index(x['id'])+1) if x['id'] in x['order'] else 0) for x in values)
    rows.append([label,sum(x['hit'] for x in values),sum(x['correct'] for x in values),mrr,mean(x['ms'] for x in values),mean(x['seconds'] for x in values),str(Counter(x['order'][0] for x in values).most_common(2))])
metrics=table(['Схема','Top-1 из 10','Ответы из 10','MRR','Поиск, мс','Модель, с','Частые ID и число появлений'],rows)
sample=table(['Метод','Порядок ID','Ответ'],[[key,str(v[8]['order']),v[8]['answer']] for key,v in groups.items()])
report(f"""# Гибридный поиск и два реранкера

У вымышленной библиотеки два филиала. Похожие документы содержат разные сроки, цены и аудитории. Каждому из десяти вопросов соответствует один документ с тем же номером от 0 до 9. Это позволяет отдельно проверять поиск и генерацию.

## Методика

Текст кодируется через multilingual-e5-base с префиксами query и passage либо all-MiniLM-L6-v2. Векторы получены усреднением без заполняющих токенов и нормализацией. BM25 использует слова без приведения к начальной форме. EnsembleRetriever объединяет ранги с c=10. Последние два числа в обозначении задают вес семантического поиска и k каждого ретривера. Например, 0.7-5 означает веса 0,7 и 0,3 при пяти кандидатах от каждого источника.

Оба Cross-Encoder получили один список кандидатов E5 0.7-5. В модель Qwen3 14B поступал только первый фрагмент после сортировки. Hit проверяет ID на первом месте, MRR — среднее обратное место нужного фрагмента, ноль при пропуске. Ответ считается правильным при наличии эталонного числа, кода или основы названия дня недели. Это узкая проверка для коротких ответов.

{metrics}

Измерение включает кодирование запроса, объединение и при необходимости повторную сортировку. Загрузка весов исключена. Для сравнения настроек время одного кодирования переиспользовано.

## Пример с аудиторией B17

Вопрос «В какую аудиторию в центре идти на семинар?» требует документ 8.

{sample}

У MiniLM-cross эта запись оказывается пятой. Модель корректно ответила «НЕТ» по неподходящему фрагменту. BGE поднял нужную запись на первое место и вернул B17. Для выходного северного филиала произошёл похожий переход от «НЕТ» к «Пятница».

## Выбор параметров

Для быстрого ответа достаточно E5 с весом 0,7 и k=3. Повышение k до 5 само по себе сохранило 7 попаданий. Сдвиг веса в пользу BM25 оставил только 2. Русские окончания и схожие названия филиалов осложняют лексическое сопоставление. Если приоритетом является качество, выбираю E5 0.7-5 и bge-reranker-v2-m3, который дал 10 из 10. У ms-marco-MiniLM-L-6-v2 только одно попадание. Это сравнение относится к десяти русским запросам. Для внедрения потребуются независимые тексты, вопросы без ответа и отдельный контроль задержек.
""")
