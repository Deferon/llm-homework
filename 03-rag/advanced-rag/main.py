"""Честная проверка гибридного поиска. Десять вопросов, синтетические документы двух филиалов."""
from common import *
import numpy as np, gc, torch
from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers import EnsembleRetriever
torch.set_num_threads(5)
os.environ['HF_HUB_OFFLINE']='1'
facts=[
('Абонемент в центре позволяет брать книги на 21 день.','Сколько дней можно держать у себя издание из центра?','21'),
('На Севере срок выдачи книг составляет 14 дней.','Когда пора возвращать книгу в северный филиал, через сколько дней?','14'),
('В центре читальный зал закрывается в 19:00.','До которого часа я могу читать в центре?','19:00'),
('Северный читальный зал закрывается в 20:30.','Время закрытия зала на Севере?','20:30'),
('В центре печать стоит 8 рублей за лист.','Сколько рублей берут за одну страницу печати в центре?','8'),
('Печать на Севере стоит 6 рублей за страницу.','Цена распечатки листа в северной библиотеке?','6'),
('Северный филиал закрыт по пятницам.','Какой день недели на Севере выходной?','пятниц'),
('В центре санитарный день по средам, библиотека закрыта.','Когда в центре санитарный день?','сред'),
('В центре код аудитории для семинаров B17.','В какую аудиторию в центре идти на семинар?','b17'),
('В северном филиале лекции проводят в аудитории A35.','Номер комнаты для лекций на Севере?','a35')]
texts=[x[0] for x in facts]
docs=[Document(page_content=t,metadata={'id':i}) for i,t in enumerate(texts)]
queries=[x[1] for x in facts]
def assets(repo):
    base=Path.home()/'.cache'/'huggingface'/'hub'/('models--'+repo.replace('/','--'))/'snapshots'
    return next(x.parent for x in base.glob('*/model.safetensors'))
def tokens(q):return re.findall(r'\w+',q.lower())
bm=BM25Okapi(list(map(tokens,texts)))
class Fixed(BaseRetriever):
    ids:list[int]
    def _get_relevant_documents(self,query,*,run_manager):return [docs[i] for i in self.ids]
def encode(repo):
    folder=assets(repo)
    tokenizer=AutoTokenizer.from_pretrained(folder)
    model=AutoModel.from_pretrained(folder).eval()
    def emb(strings,prefix):
        batch=tokenizer([prefix+x for x in strings],padding=True,truncation=True,return_tensors='pt')
        with torch.no_grad():h=model(**batch).last_hidden_state
        mask=batch.attention_mask[:,:,None]
        return torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1)).numpy()
    e5='e5' in repo
    vec=emb(texts,'passage: ' if e5 else '')
    out=[]
    for q in queries:
        t=time.perf_counter()
        order=np.argsort(-(vec@emb([q],'query: ' if e5 else '')[0])).tolist()
        out.append((order,time.perf_counter()-t))
    return out
def rerank(path,candidates):
    tokenizer=AutoTokenizer.from_pretrained(path)
    model=AutoModelForSequenceClassification.from_pretrained(path).eval()
    result=[]
    for q,(order,seconds) in zip(queries,candidates):
        t=time.perf_counter()
        batch=tokenizer([q]*len(order),[texts[i] for i in order],padding=True,return_tensors='pt')
        with torch.no_grad():scores=model(**batch).logits.flatten().tolist()
        result.append(([i for _,i in sorted(zip(scores,order),reverse=True)],seconds+time.perf_counter()-t))
    return result
def run():
    save('корпус.json',facts)
    search={}
    for repo in ['intfloat/multilingual-e5-base','sentence-transformers/all-MiniLM-L6-v2']:
        rankings=encode(repo)
        gc.collect()
        for w,k in [(.7,3),(.3,3),(.7,5)]:
            label=f'{repo.split("/")[-1]}-{w}-{k}'
            results=[]
            for q,(semantic,latency) in zip(queries,rankings):
                t=time.perf_counter()
                sparse=np.argsort(-bm.get_scores(tokens(q))).tolist()
                retriever=EnsembleRetriever(retrievers=[Fixed(ids=semantic[:k]),Fixed(ids=sparse[:k])],weights=[w,1-w],c=10)
                order=[d.metadata['id'] for d in retriever.invoke(q)]
                results.append((order,latency+time.perf_counter()-t))
            search[label]=results
    base=search['multilingual-e5-base-0.7-5']
    for label,path in [('MiniLM-cross',LAB/'reranker'),('bge-reranker-v2-m3',assets('BAAI/bge-reranker-v2-m3'))]:
        search[label]=rerank(path,base)
        gc.collect()
        save('поиск.json',search)
    answers=[]
    for label,results in search.items():
        for i,(order,elapsed) in enumerate(results):
            response=generate('Фрагмент — '+texts[order[0]]+'\nВопрос — '+queries[i],
                'Ответь только по фрагменту одним словом, числом или временем. Если сведений нет, напиши НЕТ.',limit=25)
            key=facts[i][2]
            correct=bool(re.search(r'(?<!\d)'+re.escape(key)+r'(?!\d)',response['answer'].lower()))
            answers.append(dict(config=label,id=i,order=order,ms=round(elapsed*1000,3),hit=order[0]==i,correct=correct,**response))
            save('ответы.json',answers)
        print(label,sum(x['correct'] for x in answers if x['config']==label))
if __name__=='__main__':run()
