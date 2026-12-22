"""Повторная генерация Qwen4 на тех же контекстах, без переиндексации и без оценки самой себя."""
import json
from pathlib import Path
import httpx
import run

ROOT=Path(__file__).resolve().parent
def main():
    rows=json.loads((ROOT/'dataset.json').read_text('utf-8'))
    dest=ROOT/'qwen4.json'
    past={r['id']:r for r in json.loads(dest.read_text('utf-8'))} if dest.exists() else {}
    output=[]
    with httpx.Client(timeout=180,trust_env=False) as client:
        for r in rows:
            key=r['id']
            old=past.get(key)
            if old and all(old[k]==r[k] for k in ('question','contexts')):
                row=old
            else:
                answer,ms=run.ask(client,r['question'],r['contexts'],model='ibym-qwen4',
                                  server='http://127.0.0.1:8784/v1')
                row=dict(id=key,question=r['question'],contexts=r['contexts'],
                         answer=answer,generation_ms=ms,model='ibym-qwen4')
            output.append(row)
            dest.write_text(json.dumps(output,ensure_ascii=False,indent=2),'utf-8')
            print(key,row['answer'][:90],flush=True)

if __name__=='__main__':
    main()
