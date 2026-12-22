"""Отдельный контроль бюджета вывода. Примеры теста не участвуют в оптимизации."""
from main import *
def control():
    _,_,test=data()
    log=ROOT/'бюджет.jsonl'
    log.write_text('',encoding='utf-8')
    instruction=json.loads((ROOT/'heavy.json').read_text('utf-8'))['prompt']
    for i,ex in enumerate(test):
        t=time.perf_counter()
        r=httpx.post('http://127.0.0.1:1234/v1/chat/completions',json=dict(model='ibym-agent',temperature=0,max_tokens=540,
            messages=[dict(role='system',content=instruction+' Use at most 180 words. Present a compact calculation and end with one line FINAL=integer. /no_think'),
            dict(role='user',content=ex.problem+'\nEnd with FINAL=integer. /no_think')]),trust_env=False,timeout=140)
        r.raise_for_status()
        d=r.json()
        answer=d['choices'][0]['message']['content'].split('</think>')[-1].strip()
        match=re.search(r'FINAL\s*=\s*(\d{1,3})\s*[.]?$',answer,re.I)
        result=int(match[1]) if match else None
        record=dict(index=i,predicted=result,reference=ex.answer,correct=result==ex.answer,stop=d['choices'][0]['finish_reason'],
            tokens=d['usage'],seconds=round(time.perf_counter()-t,3))
        with log.open('a',encoding='utf-8') as f:print(json.dumps(record),file=f)
        print(i,record['correct'],record['stop'])
if __name__=='__main__':control()
