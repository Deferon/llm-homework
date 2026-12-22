"""Полные выборки из практики. Инструкции оптимизируются только на train и dev."""
import os,random,json,time,re,threading,concurrent.futures as cf
from pathlib import Path
import pyarrow.parquet as pq, httpx
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['DSPY_DISABLE_CACHE']='1'
import dspy
ROOT=Path(__file__).parent
WORK=Path(os.environ['LOCALAPPDATA'])/'NetologyIBYM'/'work'
http=httpx.Client(base_url='http://127.0.0.1:8896/v1/',timeout=120,trust_env=False)
lock=threading.Lock()
def data():
    splits=[]
    for name in ['AI-MO/aimo-validation-aime','MathArena/aime_2025']:
        path=WORK/(name.split('/')[1]+'.parquet')
        if not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            r=httpx.get(f'https://huggingface.co/datasets/{name}/resolve/main/data/train-00000-of-00001.parquet',follow_redirects=True,timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)
        splits.append([dspy.Example(problem=x['problem'],answer=int(x['answer'])).with_inputs('problem') for x in pq.read_table(path).to_pylist()])
    dev,test=splits
    random.Random(0).shuffle(dev)
    assert not {x.problem for x in dev}&{x.problem for x in test}
    return dev[:45],dev[45:],test
class Solve(dspy.Signature):
    """Solve the problem and provide the answer in the correct format."""
    problem=dspy.InputField()
    answer=dspy.OutputField()
class MathAdapter(dspy.ChatAdapter):
    """В вычислительном бюджете малого GPU прогнозируем число напрямую."""
    def __call__(self,lm,lm_kwargs,signature,demos,inputs):
        if 'problem' not in inputs or 'answer' not in signature.output_fields:
            return super().__call__(lm,lm_kwargs,signature,demos,inputs)
        t=time.perf_counter()
        payload=dict(model='hw-small',messages=[dict(role='system',content=signature.instructions),
            dict(role='user',content=inputs['problem']+'\nOutput only one integer from 0 to 999.')],
            temperature=0,max_tokens=6,grammar='root ::= [0-9] [0-9]? [0-9]?')
        res=http.post('chat/completions',json=payload)
        res.raise_for_status()
        d=res.json()
        answer=d['choices'][0]['message']['content'].strip()
        with lock:
            with (ROOT/('запросы-'+mode+'.jsonl')).open('a',encoding='utf-8') as f:
                print(json.dumps(dict(id=indices[inputs['problem']],phase=phase,prompt=signature.instructions,answer=answer,elapsed=time.perf_counter()-t,usage=d['usage']),ensure_ascii=False),file=f)
        return [{'answer':answer}]
def grade(example,prediction,trace=None,pred_name=None,pred_trace=None):
    raw=str(getattr(prediction,'answer','')).strip()
    ok=int(raw.isdigit() and int(raw)==example.answer)
    return dspy.Prediction(score=ok,feedback='Correct.' if ok else f'Predicted {raw}, target {example.answer}. Suggest a general mathematical method. Do not copy answers.')
def evaluate(program,part):
    def one(ex):
        pred=program(problem=ex.problem)
        return dict(id=indices[ex.problem],answer=pred.answer,target=ex.answer,ok=grade(ex,pred).score)
    with cf.ThreadPoolExecutor(4) as pool: rows=list(pool.map(one,part))
    return dict(correct=sum(x['ok'] for x in rows),n=len(rows),rows=rows)
def run():
    global phase,mode,indices
    train,dev,test=data()
    indices={x.problem:i for i,x in enumerate(train+dev+test)}
    assert len(indices)==120
    for mode in ('medium','heavy'):
        out=ROOT/(mode+'.json')
        if out.exists(): continue
        (ROOT/('запросы-'+mode+'.jsonl')).write_text('',encoding='utf-8')
        (ROOT/('рефлексия-'+mode+'.jsonl')).write_text('',encoding='utf-8')
        phase='fit'
        lm=dspy.LM('openai/hw-small',api_base='http://127.0.0.1:8896/v1',api_key='local',cache=False,temperature=0,max_tokens=12)
        dspy.configure(lm=lm,adapter=MathAdapter())
        def reflect(candidate,reflective_dataset,components_to_update):
            prompt='Improve the math solver instruction based on errors. Give general methods, no answers. Current: '+str(candidate)+' Examples: '+str(reflective_dataset)[:9200]
            res=httpx.post('http://127.0.0.1:1234/v1/chat/completions',timeout=120,trust_env=False,
                json=dict(model='ibym-agent',temperature=.45,max_tokens=125,messages=[dict(role='user',content=str(prompt)[-11000:]+'\nReturn a general instruction under 55 words inside triple backticks. /no_think')]))
            res.raise_for_status()
            r=res.json()['choices'][0]['message']['content'].split('</think>')[-1].strip()
            with (ROOT/('рефлексия-'+mode+'.jsonl')).open('a',encoding='utf-8') as f: print(json.dumps(r,ensure_ascii=False),file=f)
            return {k:r.strip(chr(96)).strip() for k in components_to_update}
        optimizer=dspy.GEPA(metric=grade,auto=mode,num_threads=4,reflection_minibatch_size=8,
            track_stats=True,instruction_proposer=reflect,reflection_lm=lm,seed=0)
        t=time.perf_counter()
        best=optimizer.compile(dspy.Predict(Solve),trainset=train,valset=dev)
        values=dict(strategy=mode,seconds=time.perf_counter()-t,prompt=best.signature.instructions,
            budget=optimizer.max_metric_calls,candidates=best.detailed_results.candidates)
        for phase,part in [('train',train),('validation',dev),('test',test),('repeat',test)]:
            values[phase]=evaluate(best,part)
        phase='baseline'
        values['baseline']=evaluate(dspy.Predict(Solve),test)
        out.write_text(json.dumps(values,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
        print(mode,values['seconds'],values['test']['correct'])
if __name__=='__main__': run()
