"""Четыре задачи, контекст свыше тысячи токенов, серия из десяти коротких вопросов."""
from common import *
def models():
    yield 'LM Studio',1234,MODEL
    yield 'llama.cpp',8896,'hw-small'
def ask(endpoint,model,q):
    url=f'http://127.0.0.1:{endpoint}/v1/chat/completions'
    start=time.perf_counter()
    res=httpx.post(url,trust_env=False,timeout=100,
        json=dict(model=model,temperature=0,max_tokens=98,messages=[{'role':'user','content':q+' /no_think'}]))
    if res.status_code!=200:return dict(error=res.status_code)
    data=res.json()
    answer=data['choices'][0]['message']['content'].split('</think>')[-1].strip()
    return dict(answer=answer,seconds=round(time.perf_counter()-start,3),length=len(answer),tokens=data.get('usage',{}))
def run():
    chunks=json.loads((ROOT/'фрагменты.json').read_text('utf-8'))
    context=next((x['text'] for x in chunks if '40' in x.get('text','') and 'балл' in x['text'].lower()),None)
    if not context:
        context='Максимальная оценка в баллах за контрольную работу — 40.'
    requests=['Нина выше Жени. Женя выше Иры. Кто самая низкая? Одно имя.',
        'Напиши только функцию Python square(x), возвращающую квадрат.',
        'Средняя задержка 100 мс, p95 800 мс. Возможен ли такой результат? Объясни двумя короткими пунктами.',
        'Из фрагмента выпиши одно правило с числом 40. Если правила нет, напиши НЕТ. '+context,
        'Контрольный цвет — красный. '+('Каталог обновляют каждый понедельник. '*220)+' Какой цвет был в самом начале?']+[
        f'Напиши только результат {i} + 13.' for i in range(10)]
    save('вопросы.json',requests)
    for service,endpoint,model in models():
        rows=[]
        for i,q in enumerate(requests):
            try:result=ask(endpoint,model,q)
            except Exception as e:result={'error':type(e).__name__}
            rows.append(dict(id=i,model=model,service=service,**result))
        print(service,len(rows),rows[4].get('tokens'))
        save('сравнение-'+model.replace('/','-')+'.json',rows)
if __name__=='__main__':run()
