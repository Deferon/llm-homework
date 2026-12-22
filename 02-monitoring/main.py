"""Langfuse. Учебная сортировка заявок в службу поддержки."""
from common import *
from langfuse import Langfuse,propagate_attributes
from langfuse.experiment import Evaluation
import random,itertools
from statistics import mean
config=dict(x.split('=',1) for x in (LAB/'lf.env').read_text().splitlines()) if (LAB/'lf.env').exists() else {}
lf=Langfuse(base_url='http://127.0.0.1:3086',public_key=config.get('LANGFUSE_INIT_PROJECT_PUBLIC_KEY'),
        secret_key=config.get('LANGFUSE_INIT_PROJECT_SECRET_KEY'),timeout=45)
cases=[
 ('Не приходит код для входа','вход'),('Когда привезут книгу?','доставка'),('Дважды сняли деньги','оплата'),
 ('Пропал пароль','вход'),('Можно оплатить картой?','оплата'),('Посылка потерялась','доставка'),
 ('Где мой чек?','оплата'),('Нужно сменить логин','вход'),('Хочу перенести дату курьера','доставка'),
 ('Не смог войти после оплаты','вход')]
template='Выбери одно слово из списка вход, оплата, доставка. Учитывай основную проблему. Других слов не пиши.'
versions=[
 [{'role':'user','content':'Определи тему обращения. {{q}}'}],
 [{'role':'user','content':template+' Обращение — {{q}}'}],
 [{'role':'system','content':template+' Чек относится к оплате.'},{'role':'user','content':'{{q}}'}]]
def setup():
    prompts={}
    for i,body in enumerate(versions,1):
        key='v'+str(i)
        p=lf.create_prompt(name='support-ibym',type='chat',prompt=body,labels=[key])
        prompts[key]=lf.get_prompt('support-ibym',type='chat',version=p.version,cache_ttl_seconds=0)
    return prompts
def run():
    assert lf.auth_check()
    prompts=setup()
    save('версии.json',[dict(number=p.version,template=p.prompt) for p in prompts.values()])
    (ROOT/'опыты.jsonl').write_text('',encoding='utf-8')
    def send(group,q,target='',v='v1',temp=0,limit=28,extra='',seed=1):
        entry=prompts[v]
        msgs=entry.compile(q=q)
        if extra: msgs=[{'role':'system','content':extra},{'role':'user','content':q}]
        opts=dict(temperature=temp,max_tokens=limit,top_p=.9,seed=seed)
        with propagate_attributes(user_id='learner-synthetic',session_id='support-ibym',tags=['test',group,v]):
            with lf.start_as_current_observation(name=group,as_type='generation',model=MODEL,
                input=msgs,model_parameters=opts,metadata=dict(version=v,**opts),prompt=None if extra else entry) as obs:
                row=generate(msgs[-1]['content'],temp=temp,limit=limit,history=msgs[:-1],top_p=.9,seed=seed)
                answer=row['answer']
                valid=answer.strip('. ').casefold()==target
                label=target in answer.casefold() if target else False
                score=5 if valid else 3 if label else 1
                u=row['tokens']
                obs.update(output=answer,usage_details=dict(input=u['prompt_tokens'],output=u['completion_tokens']),metadata={'rating_proxy':score,'length':len(answer)})
                trace=lf.get_current_trace_id()
                if target: lf.score_current_trace(name='rating_proxy',value=float(score))
                append('опыты.jsonl',dict(group=group,version=v,trace=trace,q=q,target=target,exact=valid,rating=score,**row))
        return answer
    for q,y in cases:send('baseline',q,y)
    for v in prompts:
        for q,y in cases[:5]:send('versions',q,y,v)
    rng=random.Random(44)
    for i in range(15):
        pair=['A','B']
        rng.shuffle(pair)
        for tag in pair:
            send(tag,*cases[i%10],v='v1' if tag=='A' else 'v3',temp=.6,seed=i)
    for temp,n,style,j in itertools.product([.2,.7,1.],[12,48],['Придумай одно нейтральное название','Придумай одно образное название'],range(3)):
        send('parameters','Приложение напоминает о доставке. Дай название и короткий слоган.',temp=temp,limit=n,extra=style,seed=300+j)
    dataset=[dict(input=q,expected_output=y,metadata={'type':'support'}) for q,y in cases]
    save('dataset.json',dataset)
    def task(*,item,**kwargs):
        return send('evaluation',item['input'],item['expected_output'],v='v2')
    def exact(*,output,expected_output,**kwargs):
        return Evaluation(name='exact',value=int(output==expected_output))
    def judge(*,input,output,expected_output,**kwargs):
        q=f'Обращение {input}. Категория {output}. Эталон {expected_output}. Эквивалентны ли категории? Только 1 или 0.'
        res=send('judge',q,limit=10,extra='Оцени совпадение смысла. Отвечай одним числом.')
        return Evaluation(name='meaning',value=int(res.strip()=='1'))
    def aggregate(*,item_results,**kwargs):
        return Evaluation(name='mean_accuracy',value=mean(float(e.value) for r in item_results for e in r.evaluations if e.name=='exact'))
    result=lf.run_experiment(name='support-triage',data=dataset,task=task,evaluators=[exact,judge],run_evaluators=[aggregate],max_concurrency=1)
    save('эксперимент.json',[dict(trace=r.trace_id,output=r.output,metrics={x.name:x.value for x in r.evaluations}) for r in result.item_results])
    print(result.format()[:500])
    lf.flush()
if __name__=='__main__':run()
