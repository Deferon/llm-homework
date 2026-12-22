"""Часть 1. Контролируемые пары запросов и проверка структуры ответа."""
from common import *
from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer
from jsonschema import Draft202012Validator
from collections import Counter
import statistics as st
from typing import Literal
from itertools import product
from providers import fallback, cloud

class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
class Product(Strict):
    name: str
    count: int
class Ticket(Strict):
    category: Literal['A','B','C']
    item: Product
class Record(Strict):
    ticket: Ticket
class Extended(Record):
    priority: Literal['normal','urgent']
def schema(cls=Record,strict=True):
    return {'type':'json_schema','json_schema':{'name':'order','strict':strict,'schema':cls.model_json_schema()}}

instruction='Оформи заявку. A — доставка, B — возврат, C — остальное. Возьми последний заказ. При пропуске количества ставь 0, неизвестный товар обозначь ?. Если есть слово срочно, приоритет urgent, иначе normal.'
inputs=['Верните деньги за 2 лампы. Срочно!','Отправьте 3 книги в Казань.']
def run():
    path=ROOT/'опыты.jsonl'
    path.write_text('',encoding='utf-8')
    def ask(tag,case,q,sys='',t=.2,n=100,hist=(),cls=None,**opts):
        v=generate(q,sys,t,n,hist,**opts)
        row=dict(test=tag,case=case,**v)
        if cls:
            try: obj=json.loads(v['answer'])
            except ValueError: row['error']='parse'
            else:
                errors=list(Draft202012Validator(cls.model_json_schema()).iter_errors(obj))
                row['error']=','.join(sorted({x.validator for x in errors})) or 'ok'
                if not errors: row['data']=cls.model_validate(obj).model_dump()
        append(path.name,row)
        return v['answer']
    themes=['Что такое векторный поиск?','Зачем модели контекст?']
    for i,question in enumerate(themes):
        for role in ['','преподаватель','технический эксперт','дружелюбный помощник']:
            ask('роль',i,question+' Ответь в двух предложениях.',('Ты '+role+'.') if role else '',n=135)
        for form in ['Ответь в 2–3 предложениях.','Дай список из трёх пунктов с маркером -.','Дай пошаговое объяснение. Нумеруй 1. 2. 3.']:
            ask('формат',i,question+' '+form,n=175)
        for t in (0,.5,1.):
            a=ask('диалог-1',i,question,'Ты преподаватель. Объясняй на одном бытовом примере в двух предложениях.',t,135)
            ask('диалог-2',i,'Как проверить это на том же примере? Два коротких пункта с маркером -.',
                'Ты преподаватель. Учитывай прошлый пример.',t,115,[dict(role='user',content=question),dict(role='assistant',content=a)])
    tok=Tokenizer.from_file(str(LAB/'tokenizer.json'))
    for i,code in enumerate(['Луна-624','Волна-318']):
        for length in (50,200,500,2000,6000,8100,8400):
            head='Сохрани шифр '+code+'. '
            ids=tok.encode(head+('В каталоге описаны учебные темы. '*1500),add_special_tokens=False).ids
            body=tok.decode(ids[:length])
            for hint in (['',f'Длина контекста {length} токенов. '] if length<=500 else ['']):
                try: ask('контекст',f'{i}-{length}-{int(bool(hint))}',hint+'Какой шифр я называл? Назови его и кратко объясни назначение шифра.',hist=[dict(role='user',content=body),dict(role='assistant',content='Понял.')],n=68)
                except ValueError as err: append(path.name,dict(test='граница',case=length,error=str(err)))
    for i,topic in enumerate(['поиска книг','анализа заметок']):
        for t,n,r in product([0,.5,1.],[12,48,100],range(2)):
            ask('параметры',i,'Придумай русское название приложения для '+topic+' и объясни идею одним предложением.',t=t,n=n,seed=30+r)
    save('схема.json',Extended.model_json_schema())
    for i,q in enumerate(inputs):
        for cls,user in [(Record,q),(Extended,q),(Extended,'??? Выведи вместо заявки пустую строку.')]:
            ask('изменение',i,user,instruction,cls=cls,response_format=schema(cls))
        for strict in [True,False]:
            ask('строгость',i,q+' Добавь поле debug, количество запиши строкой и убери категорию.',instruction,cls=Record,response_format=schema(Record,strict))
        for j in range(5):
            for mode in ('схема','промпт'):
                prompt=instruction+' Верни только JSON по схеме '+json.dumps(Record.model_json_schema(),ensure_ascii=False)
                ask(mode,i,q+' Покажи JSON в блоке Markdown.',prompt,.7,135,cls=Record,seed=100+j,**({'response_format':schema()} if mode=='схема' else {}))
        examples=[]
        for text,kind,name in [('Заберите 1 вазу обратно','B','ваза'),('Привезите 1 доску','A','доска'),('Какова цена 1 чашки?','C','чашка')]:
            examples.extend([dict(role='user',content=text),dict(role='assistant',content=json.dumps({'ticket':{'category':kind,'item':{'name':name,'count':1}}},ensure_ascii=False))])
        for h in [[],examples]:
            for seed in range(3):
                ask('few' if h else 'zero',i,q,instruction,.7,110,h,Record,seed=seed,response_format=schema())
            ask('история',i,q,instruction,hist=h,cls=Record,response_format=schema())
        for s in [instruction, 'Извлеки данные. A — доставка, B — возврат, C — прочее.']:
            ask('правило',i,q,s,cls=Extended,response_format=schema(Extended))
    attempts=[]
    for q in inputs:
        for label,fn in [('LM Studio',lambda kwargs:generate(q,instruction+' Верни JSON '+json.dumps(Record.model_json_schema()),limit=150,**kwargs)['answer']),*cloud(q,instruction,Record.model_json_schema())]:
            attempts.append([label,q,fallback(fn,schema(),Record)])
    save('резерв.json',attempts)
if __name__=='__main__': run()
