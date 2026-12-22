"""Одинаковые вопросы к локальным движкам. Клиент измеряет поток до первого непустого фрагмента."""
from common import *
import subprocess,sys,psutil,contextlib,threading,concurrent.futures as cf,statistics as st
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(LAB/'tokenizer.json'))
def count(s):return len(tok.encode(s,add_special_tokens=False).ids)
def prompt(n):
    tail=' Назови две причины проверять ответы модели. Уложись в два предложения.'
    text='Сравнение моделей проводят на одинаковых задачах. Примеры включают поиск по документам, оценку полноты и тестирование формата. '*80
    return tok.decode(tok.encode(text).ids[:n-count(tail)])+tail
problems=['Вера выше Иры, Ира выше Лены. Кто ниже всех? Только имя.','17 * 23 = ? Только число.',
          'Дай только Python функцию square(x), возвращающую квадрат числа.','Объясни в двух фразах, что делает attention.',
          'Перескажи одной фразой. Открытие выставки перенесли с понедельника на среду из-за ремонта зала.']
def vram():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).splitlines()[0])
def stream(port,model,text,n=55):
    start=time.perf_counter()
    first=None
    answer=''
    usage={}
    with client.stream('POST',f'http://127.0.0.1:{port}/v1/chat/completions',
        json=dict(model=model,temperature=0,stream=True,stream_options={'include_usage':True},
            max_tokens=n,messages=[{'role':'user','content':text+' /no_think'}])) as r:
        if r.status_code!=200:raise ValueError(r.read()[:180])
        for line in r.iter_lines():
            if not line.startswith('data:') or '[DONE]' in line:continue
            chunk=json.loads(line[5:])
            if chunk.get('usage'):usage=chunk['usage']
            if chunk.get('choices'):
                token=chunk['choices'][0]['delta'].get('content') or ''
                if token and first is None:first=time.perf_counter()
                answer+=token
    end=time.perf_counter()
    qty=usage.get('completion_tokens') or count(answer)
    return dict(prompt_tokens=usage.get('prompt_tokens',count(text)),tokens=qty,ttft=round(first-start,4) if first else None,
        seconds=round(end-start,4),tps=round((qty-1)/max(.0001,end-first),2) if first and qty>1 else None,text=answer.strip())
def gg(q='Q4_K_M'):
    return next(LAB.glob('*'+q+'.gguf'))
def wait(port,p):
    for _ in range(600):
        if p.poll() is not None: raise RuntimeError(f'Сервер остановился {p.returncode}')
        try:
            if client.get(f'http://127.0.0.1:{port}/v1/models',timeout=1).is_success:return
        except httpx.HTTPError:pass
        time.sleep(.15)
    raise TimeoutError(port)
@contextlib.contextmanager
def process(args,env=None):
    with (LAB/'bench-server.log').open('ab') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=log,env=env)
        try:yield proc
        finally:
            proc.terminate()
            proc.wait(timeout=30)
def measure(model,device,identifier,stress=False):
    if (ROOT/(identifier+'.json')).exists():return
    mem=vram()
    t=time.perf_counter()
    args=[LAB/'llama'/'llama-server.exe','-m',model,'--port','8897','--host','127.0.0.1','-ngl',
          '0' if device=='cpu' else '99','-np','5' if stress else '1','-c','10240' if stress else '2048','--alias','test','--no-webui','-t','6']
    with process(args) as p:
        wait(8897,p)
        load=time.perf_counter()-t
        ps=psutil.Process(p.pid)
        ask=lambda q:stream(8897,'test',q,72)
        first=ask(prompt(200))
        ps.cpu_percent()
        rows=dict(model=model.name,bytes=model.stat().st_size,device=device,load=round(load,3),runs=[first,ask(prompt(200)),ask(prompt(200))])
        rows['cpu_percent']=round(ps.cpu_percent()/psutil.cpu_count(),2)
        rows['rss_MiB']=round(ps.memory_info().rss/2**20,2)
        rows['vram_delta_MiB']=vram()-mem
        rows['long']=ask(prompt(610))
        rows['tasks']=[ask(q) for q in problems]
        if stress:
            def short(i):return stream(8897,'test',f'Пример {i}. Объясни пользу тестирования в одном предложении.',32)
            rows['sequential']=list(map(short,range(10)))
            with cf.ThreadPoolExecutor(5) as pool:
                start=time.perf_counter()
                rows['parallel']=list(pool.map(short,range(10,15)))
                rows['wall']=time.perf_counter()-start
        save(identifier+'.json',rows)
        print(identifier,load,first['tps'],rows['rss_MiB'])
def compare():
    if not (ROOT/'LMStudio.json').exists():
        t=time.perf_counter()
        subprocess.run(['lms','load','qwen2.5-0.5b-instruct','--identifier','ibym-bench','--context-length','2048','--ttl','120','-y'],check=True,stdout=subprocess.DEVNULL)
        try:save('LMStudio.json',dict(load=time.perf_counter()-t,runs=[stream(1234,'ibym-bench',prompt(200),72) for _ in range(3)]))
        finally:subprocess.run(['lms','unload','ibym-bench'],check=True)
    if not (ROOT/'Ollama.json').exists():
        exe=LAB/'ollama'/'ollama.exe'
        env=dict(os.environ,OLLAMA_HOST='127.0.0.1:11485',OLLAMA_MODELS=str(LAB/'ollama-models'),OLLAMA_NO_CLOUD='1')
        (LAB/'Modelfile').write_text('FROM ./'+gg().name+'\nPARAMETER num_ctx 2048\n')
        t=time.perf_counter()
        with process([exe,'serve'],env) as p:
            wait(11485,p)
            subprocess.run([exe,'create','ibymbench','-f','Modelfile'],env=env,cwd=LAB,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            client.post('http://127.0.0.1:11485/api/generate',json={'model':'ibymbench','keep_alive':'1m'}).raise_for_status()
            save('Ollama.json',dict(load=time.perf_counter()-t,runs=[stream(11485,'ibymbench',prompt(200),72) for _ in range(3)]))
            client.post('http://127.0.0.1:11485/api/generate',json={'model':'ibymbench','keep_alive':0})
def run():
    save('запросы.json',dict(short=prompt(200),long=prompt(610),tasks=problems))
    measure(gg(),'cpu','CPU',True)
    measure(gg(),'gpu','GPU',True)
    for q in ['Q4_K_M','Q5_K_M','Q8_0']:measure(gg(q),'cpu',q)
    compare()
    for size in ('8B','14B'):
        folder=Path.home()/'.lmstudio'/'models'/'lmstudio-community'
        path=next(folder.glob(f'Qwen3*{size}*/*{size}*Q4_K_M.gguf'))
        measure(path,'cpu',size)
if __name__=='__main__':run()
