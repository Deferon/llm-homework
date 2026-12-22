"""Измерение запросов к локальному OpenAI-совместимому серверу. Журнал в JSONL."""
from pathlib import Path
import os, json, time, re
import httpx
ROOT = Path(__file__).resolve().parent
LAB = Path(os.getenv("LOCALAPPDATA",Path.home())) / "NetologyIBYM" / "work"
MODEL = os.getenv("HW_MODEL","ibym-agent")
client = httpx.Client(base_url='http://127.0.0.1:1234/v1/',trust_env=False,timeout=140)
def save(name, value):
    (ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def append(name, value):
    with (ROOT/name).open('a',encoding='utf-8') as f:
        print(json.dumps(value,ensure_ascii=False),file=f)
def generate(question, system='', temp=0, limit=90, history=(), model=MODEL, **kwargs):
    messages = ([dict(role='system',content=system)] if system else [])+list(history)
    messages.append(dict(role='user',content=question+' /no_think'))
    data = dict(model=model,messages=messages,temperature=temp,max_tokens=limit,**kwargs)
    start=time.perf_counter()
    res=client.post('chat/completions',json=data)
    if res.status_code!=200:
        raise ValueError(f'{res.status_code} {res.text[:300]}')
    out=res.json()
    choice=out['choices'][0]
    content=(choice['message'].get('content') or '').split('</think>')[-1].strip()
    return dict(request=data, answer=content, seconds=round(time.perf_counter()-start,4),
                stop=choice['finish_reason'], tokens=out['usage'])
def mdtable(headers, rows):
    return '\n'.join('| '+' | '.join(str(x).replace('|','∣').replace('\n',' ') for x in row)+' |'
                     for row in [headers,['---']*len(headers),*rows])
def report(text):
    (ROOT/'Отчёт.md').write_text(text.strip()+'\n',encoding='utf-8')
    print(text[:900])
