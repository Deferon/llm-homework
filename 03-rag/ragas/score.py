"""Пересчёт Ragas 0.4.4 по сохранённым решениям судьи и векторам, без вызова модели."""
import os
os.environ.update(RAGAS_DO_NOT_TRACK='true', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import Dataset
from ragas import EvaluationDataset, SingleTurnSample
from ragas.metrics._faithfulness import Faithfulness, NLIStatementOutput
from ragas.metrics._answer_relevance import AnswerRelevancy, ResponseRelevanceOutput
from ragas.metrics._context_precision import IDBasedContextPrecision
from ragas.metrics._context_recall import IDBasedContextRecall

ROOT=Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/name).read_text('utf-8'))

class CachedE5:
    def __init__(self):
        with np.load(ROOT/'questions.npz',allow_pickle=False) as data:
            self.data=dict(zip(data['texts'],data['vectors']))
    def embed_query(self,q):return self.data[q]
    def embed_documents(self,texts):return [self.embed_query(t) for t in texts]

def contains(text,fact):
    return re.search(r'(?<!\w)'+re.escape(fact)+r'(?!\w)',text,re.I) is not None

def main():
    rows=read('run-E5.json')+read('run-MiniLM.json')
    judge=read('judgements.json')
    gold=read('cases.json')
    faith=Faithfulness()
    ar=AnswerRelevancy()
    ar.embeddings=CachedE5()
    precision,recall=IDBasedContextPrecision(),IDBasedContextRecall()
    samples=[]
    for r in rows:
        t=judge[r['id']]
        assert t['input']==[r['question'],r['answer'],r['contexts']]
        assert gold['cases'][r['case']-1]==[r['question'],r['ground_truth'],r['source'],r['facts']]
        doc=gold['documents'][r['source']]
        n=r['size']
        refs=[f"{r['source']}-{i+1}" for i in range(0,len(doc),n)
              if any(contains(' '.join(doc[i:i+n]),f) for f in r['facts'])]
        assert len(refs)==(2 if n==1 else 1)
        for key,text in zip(r['chunks'],r['contexts'],strict=True):
            letter,start=key.split('-')
            assert text==' '.join(gold['documents'][letter][int(start)-1:int(start)-1+n])
        sample=SingleTurnSample(user_input=r['question'],response=r['answer'],reference=r['ground_truth'],
                retrieved_contexts=r['contexts'],retrieved_context_ids=r['chunks'],reference_context_ids=refs)
        samples.append(sample)
        # В этом корпусе каждое значение содержит цифры. Судья ошибочно ставил
        # noncommittal=1 даже полным ответам. Явно отмечаем только полные отказы.
        abstain=int(not re.search(r'\d',r['answer']) and 'нет' in r['answer'].lower())
        answers=[ResponseRelevanceOutput(question=q,noncommittal=abstain) for q in t['reverse']['questions']]
        scores=dict(faithfulness=faith._compute_score(NLIStatementOutput(**t['verdicts'])),
                    answer_relevancy=ar._calculate_score(answers,sample.to_dict()),
                    context_precision=precision.single_turn_score(sample),
                    context_recall=recall.single_turn_score(sample))
        r['reference_chunks']=refs
        r['abstention']=abstain
        r['both_facts']=int(all(contains(r['answer'],f) for f in r['facts']))
        for key,v in scores.items():
            assert np.isfinite(v) and -1<=v<=1.00001
            r[key]=round(float(v),5)
    assert len(EvaluationDataset(samples=samples))==36
    dataset=Dataset.from_list(rows)
    frame=dataset.to_pandas()
    assert isinstance(frame,pd.DataFrame) and frame.shape[0]==36 and frame.id.is_unique
    assert (frame.groupby(['encoder','size']).case.nunique()==6).all()
    assert frame[['question','contexts','answer','ground_truth']].notna().all().all()
    assert (frame.contexts.map(len)==3).all() and (frame[['search_ms','generation_ms']]>0).all().all()
    frame.to_parquet(ROOT/'dataset.parquet',index=False)
    assert len(pd.read_parquet(ROOT/'dataset.parquet'))==len(frame)
    (ROOT/'dataset.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),'utf-8')
    cols=['faithfulness','answer_relevancy','context_precision','context_recall','both_facts','search_ms','generation_ms']
    summary=frame.groupby(['encoder','size'])[cols].mean().round(4)
    summary.to_csv(ROOT/'metrics.csv',encoding='utf-8-sig')
    print(summary.to_string())

if __name__=='__main__':
    main()
