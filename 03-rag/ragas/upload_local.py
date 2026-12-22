"""Загрузка и контрольное чтение с локального экземпляра Langfuse."""
from pathlib import Path
import json
import os
import uuid
from langfuse import Langfuse

ROOT=Path(__file__).resolve().parent
NAME='ibym-rag-evaluation-36'
HOST='http://127.0.0.1:3086'
def client():
    file=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'NetologyIBYM/work/lf.env'
    cfg={}
    if file.exists():
        cfg=dict(line.split('=',1) for line in file.read_text('utf-8-sig').splitlines() if '=' in line)
    def key(kind):
        return os.getenv('LANGFUSE_'+kind+'_KEY') or cfg['LANGFUSE_INIT_PROJECT_'+kind+'_KEY']
    return Langfuse(base_url=HOST, public_key=key('PUBLIC'),secret_key=key('SECRET'),timeout=50)

def main():
    rows=json.loads((ROOT/'dataset.json').read_text('utf-8'))
    assert len(rows)==36
    lf=client()
    lf.create_dataset(name=NAME,description='RAG по восьми учебным документам. Два эмбеддера, три размера фрагмента, шесть вопросов.')
    ids={}
    try:
        for r in rows:
            key=str(uuid.uuid5(uuid.NAMESPACE_URL,NAME+'/'+r['id']))
            lf.create_dataset_item(id=key,dataset_name=NAME,
                input=dict(question=r['question'],contexts=r['contexts']),
                expected_output=dict(ground_truth=r['ground_truth']),
                metadata={k:v for k,v in r.items() if k not in ('question','contexts','ground_truth')})
            ids[key]=r
        ds=lf.get_dataset(NAME)
        assert len(ds.items)==len(ids)
        for obj in ds.items:
            r=ids[obj.id]
            assert obj.input==dict(question=r['question'],contexts=r['contexts'])
            assert obj.expected_output==dict(ground_truth=r['ground_truth'])
            assert obj.metadata['answer']==r['answer']
            for key in ('context_precision','context_recall','answer_relevancy','faithfulness'):
                assert obj.metadata[key]==r[key]
        receipt=dict(name=NAME,host=HOST,count=len(ds.items),verified=True,
                     items={key:r['id'] for key,r in ids.items()})
        (ROOT/'langfuse.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),'utf-8')
        print(NAME,len(ds.items),'проверено по API')
    finally:
        lf.shutdown()

if __name__=='__main__':
    main()
