"""Сравнение на одинаковых нормированных эмбеддингах, полученных из двух тематических полей."""
from common import *
import numpy as np, psutil, tempfile, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
os.environ['ANONYMIZED_TELEMETRY']='False'
def measure(engine,n):
    if engine=='Chroma':
        import chromadb
    else:
        from qdrant_client import QdrantClient,models
    rng=np.random.default_rng(42)
    dim=96
    def unit(v):return (v/np.linalg.norm(v,axis=1,keepdims=True)).astype('float32')
    titles=['Курс '+str(i%40)+', раздел '+str(i%7)+', карточка '+str(i) for i in range(n)]
    v=unit(rng.normal(size=(40,dim))[np.arange(n)%40]+.3*rng.normal(size=(n,dim)))
    queries=unit(v[:20]+.05*rng.normal(size=(20,dim)))
    exact=[set(np.argsort(-v@q)[:5].tolist()) for q in queries]
    folder=Path(tempfile.mkdtemp(prefix='ibym-db-'))
    name='collection_small' if n<1000 else 'collection_large'
    rss=lambda:psutil.Process().memory_info().rss/2**20
    initial=rss()
    start=time.perf_counter()
    if engine=='Chroma':
        db=chromadb.PersistentClient(path=str(folder))
        col=db.create_collection(name,metadata={'hnsw:space':'cosine'},embedding_function=None)
        for k in range(0,n,500):
            ids=list(range(k,min(n,k+500)))
            col.add(ids=list(map(str,ids)),embeddings=v[ids],documents=[titles[i] for i in ids],metadatas=[{'topic':i%40} for i in ids])
        def search(q,filtered=False):
            return list(map(int,col.query(query_embeddings=[q.tolist()],n_results=5,where={'topic':0} if filtered else None,include=[])['ids'][0]))
    else:
        db=QdrantClient(path=str(folder),force_disable_check_same_thread=True)
        db.create_collection(name,vectors_config=models.VectorParams(size=dim,distance=models.Distance.COSINE))
        for k in range(0,n,500):
            db.upsert(name,points=[models.PointStruct(id=i,vector=v[i].tolist(),payload={'topic':i%40,'text':titles[i]}) for i in range(k,min(n,k+500))])
        def search(q,filtered=False):
            cond=models.Filter(must=[models.FieldCondition(key='topic',match=models.MatchValue(value=0))]) if filtered else None
            return [x.id for x in db.query_points(name,query=q.tolist(),query_filter=cond,limit=5).points]
    build=time.perf_counter()-start
    ram=rss()-initial
    assert all(x%40==0 for x in search(queries[0],True))
    def query(q):
        t=time.perf_counter()
        ids=search(q)
        return {'ids':ids,'ms':(time.perf_counter()-t)*1e3}
    a=list(map(query,queries[:15]))
    repeat=list(map(query,queries[:15]))
    seq=list(map(query,queries))
    with ThreadPoolExecutor(5) as pool:
        t=time.perf_counter()
        parallel=list(pool.map(query,queries[:5]))
        wall=time.perf_counter()-t
    size=sum(x.stat().st_size for x in folder.rglob('*') if x.is_file())/2**20
    if hasattr(db,'close'):db.close()
    mean=lambda results:round(float(np.mean([x['ms'] for x in results])),3)
    result=dict(engine=engine,n=n,build_s=round(build,3),ram_MiB=round(ram,2),disk_MiB=round(size,2),
        avg_ms=mean(a),same=sum(x['ids']==y['ids'] for x,y in zip(a,repeat)),recall=round(sum(len(set(x['ids'])&y) for x,y in zip(a,exact))/75,3),
        serial_ms=mean(seq),parallel_ms=mean(parallel),batch_ms=round(wall*1000,3),first=a,repeat=repeat,serial=seq,parallel=parallel)
    save(f'{engine}-{n}.json',result)
    print(list(result.values())[:11])
if __name__=='__main__':
    if len(sys.argv)>1:measure(sys.argv[1],int(sys.argv[2]))
    else:
        import tempfile
        for e in ['Qdrant','Chroma']:
            for n in (700,5000):
                with tempfile.TemporaryDirectory() as env:
                    subprocess.run([sys.executable,__file__,e,str(n)],env=dict(os.environ,TMP=env,TEMP=env,OPENBLAS_NUM_THREADS='1'),check=True)
