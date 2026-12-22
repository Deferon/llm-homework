"""Векторный поиск top-3 и локальная генерация. Модели должны быть в локальном кэше."""
import json
import os
from pathlib import Path
from time import perf_counter
import httpx


ROOT = Path(__file__).resolve().parent
SERVER = 'http://127.0.0.1:8897/v1'
MODELS = {'MiniLM':'sentence-transformers/all-MiniLM-L6-v2', 'E5':'intfloat/multilingual-e5-base'}
DATA = json.loads((ROOT/'cases.json').read_text('utf-8'))


def chunks(n):
    rows = []
    for doc, sentences in DATA['documents'].items():
        for start in range(0,len(sentences),n):
            rows.append({'id':f'{doc}-{start+1}', 'doc':doc,
                         'content':' '.join(sentences[start:start+n])})
    return rows


def ask(client, question, contexts, model='qwen3-14b', server=SERVER):
    messages = [
        {'role':'system','content':'Ответь на русском одной короткой фразой. Используй только сведения из фрагментов ниже. Не смешивай разные объекты. Сохрани числа цифрами. Если данных для части ответа нет, так и укажи.'},
        {'role':'user','content':'\n'.join(contexts)+'\nВопрос: '+question+' /no_think'}]
    start = perf_counter()
    res = client.post(server+'/chat/completions',
                      json=dict(model=model,messages=messages,temperature=0,max_tokens=120,
                                chat_template_kwargs={'enable_thinking':False}))
    res.raise_for_status()
    choice = res.json()['choices'][0]
    content = (choice['message']['content'] or '').split('</think>')[-1].strip()
    if not content or choice['finish_reason']!='stop':
        raise ValueError('Генерация не завершена')
    return content, round((perf_counter()-start)*1000,3)


def run(label):
    import gc
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODELS[label], device='cpu', local_files_only=True)
    def embed(texts, prefix):
        values = [prefix+': '+t for t in texts] if label=='E5' else texts
        return model.encode(values,normalize_embeddings=True,batch_size=8,show_progress_bar=False)
    embed(['Прогрев модели'],'query')
    tasks = []
    for size in (1,3,6):
        rows = chunks(size)
        docs = [r['content'] for r in rows]
        vectors = embed(docs,'passage')
        for idx,(q,ref,doc,facts) in enumerate(DATA['cases'],1):
            start = perf_counter()
            scores = vectors @ embed([q],'query')[0]
            ids = np.argsort(-scores,kind='stable')[:3]
            elapsed = (perf_counter()-start)*1000
            tasks.append(dict(id=f'{label}-{size}-{idx}', encoder=label, size=size, case=idx,
                              question=q, ground_truth=ref, source=doc, facts=facts,
                              contexts=[docs[i] for i in ids], chunks=[rows[i]['id'] for i in ids],
                              similarity=[round(float(scores[i]),5) for i in ids],
                              search_ms=round(elapsed,3)))
    del model
    gc.collect()
    dest = ROOT/f'run-{label}.json'
    saved = {r['id']:r for r in json.loads(dest.read_text('utf-8'))} if dest.is_file() else {}
    output = []
    with httpx.Client(timeout=90,trust_env=False) as client:
        for t in tasks:
            old=saved.get(t['id'])
            if old and all(old[key]==t[key] for key in ('question','contexts','ground_truth')):
                t=old
            else:
                t['answer'],t['generation_ms']=ask(client,t['question'],t['contexts'])
            output.append(t)
            dest.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
            print(t['id'],t['answer'][:90],flush=True)


if __name__=='__main__':
    import sys,torch
    torch.set_num_threads(4)
    for label in sys.argv[1:] or list(MODELS):
        run(label)
