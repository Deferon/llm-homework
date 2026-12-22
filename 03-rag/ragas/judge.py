"""Локальный судья. Отдельно проверяет опору на найденный текст и восстанавливает вопросы."""
from pathlib import Path
import json
import httpx
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
SERVER = 'http://127.0.0.1:8897/v1/chat/completions'
def obj(**props):
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)

string = {'type':'string'}
claim = obj(statement=string, reason=string, verdict={'type':'integer','enum':[0,1]})
support = obj(statements=dict(type='array',items=claim,minItems=1,maxItems=3))
reverse = obj(questions=dict(type='array',items=string,minItems=3,maxItems=3),
              noncommittal={'type':'integer','enum':[0,1]})

def ask(client, prompt, schema):
    res = client.post(SERVER,json=dict(model='qwen3-14b',temperature=0,max_tokens=480,
        messages=[dict(role='user',content=prompt+' /no_think')],
        chat_template_kwargs={'enable_thinking':False},
        response_format=dict(type='json_schema',json_schema=dict(name='judge',strict=True,schema=schema))))
    res.raise_for_status()
    choice = res.json()['choices'][0]
    assert choice['finish_reason']=='stop'
    return json.loads(choice['message']['content'].split('</think>')[-1].strip())

def read(file):
    return json.loads(file.read_text('utf-8')) if file.exists() else {}

def main():
    rows = read(ROOT/'run-E5.json') + read(ROOT/'run-MiniLM.json')
    path = ROOT/'judgements.json'
    cache = read(path)
    with httpx.Client(timeout=90,trust_env=False) as client:
        for r in rows:
            key = r['id']
            args = [r['question'],r['answer'],r['contexts']]
            if cache.get(key,{}).get('input')==args:
                continue
            rev = next((t['reverse'] for t in cache.values() if t['input'][1]==r['answer']),None)
            if not rev:
                rev = ask(client,'''По данному ответу восстанови три возможные формулировки вопроса на русском.
Не придумывай названия и числа, которых нет в ответе. noncommittal=1 только для полного отказа отвечать.
Ответ ученика: '''+r['answer'],reverse)
            verdicts = ask(client,'''Оцени каждое отдельное утверждение ответа ученика по трём фрагментам.
Раздели два указанных значения на два факта. Для каждого дай краткое обоснование на русском и verdict=1,
только если это следует из фрагментов, иначе 0. Не путай разные объекты. Если ученик пишет, что данных нет,
проверь, действительно ли во фрагментах нет запрошенного значения для нужного объекта.
Вопрос: '''+r['question']+'\nОтвет: '+r['answer']+'\nФрагменты:\n'+'\n'.join(r['contexts']), support)
            assert len(rev['questions'])==3 and verdicts['statements']
            cache[key]=dict(input=args,reverse=rev,verdicts=verdicts)
            path.write_text(json.dumps(cache,ensure_ascii=False,indent=2),'utf-8')
            print(key,[s['verdict'] for s in verdicts['statements']],flush=True)
    torch.set_num_threads(4)
    model = SentenceTransformer('intfloat/multilingual-e5-base',device='cpu',local_files_only=True)
    texts = sorted({q for t in cache.values() for q in [t['input'][0],*t['reverse']['questions']]})
    vectors = model.encode(['query: '+q for q in texts],normalize_embeddings=True,batch_size=8)
    import numpy as np
    np.savez_compressed(ROOT/'questions.npz',texts=texts,vectors=vectors)

if __name__=='__main__':
    main()
