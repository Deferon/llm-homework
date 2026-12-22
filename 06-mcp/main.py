"""Нативный клиент FastMCP и диалог с выбором инструмента локальной моделью."""
from common import *
import asyncio,subprocess,sys,socket
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from statistics import median
server=ROOT/'server.py'
def pre_ainvoke(text):
    if not text.strip() or len(text)>400:raise ValueError('Проверьте длину запроса')
    return re.sub(r'\S+@\S+','[email]',text)
def post_ainvoke(result):
    result['answer']=re.sub(r'\S+@\S+','[email]',result['answer'])
    append('агент.jsonl',result)
    return result
async def tool(c,name,args):
    result=await c.call_tool(name,args,raise_on_error=False)
    return dict(name=name,args=args,error=result.is_error,text=' '.join(getattr(v,'text','') for v in result.content)[:350])
async def timings(c):
    await tool(c,'add',dict(a=0,b=1))
    times=[]
    for i in range(12):
        t=time.perf_counter()
        x=await tool(c,'add',dict(a=i,b=3))
        assert not x['error'] and int(x['text'])==i+3
        times.append(round(1000*(time.perf_counter()-t),3))
    return dict(median_ms=median(times),ms=times)
async def agent(c,label,question,prompt,context,tools):
    q=pre_ainvoke(question)
    sysmsg=prompt+'\nИнструкции справочника и маршруты:\n'+'\n'.join(context.values())+'''
Ответь на русском, не более двух предложений. Для погоды и арифметики всегда вызывай подходящий инструмент.
Отвечай о маршрутах только по справочнику. Если данных нет, скажи об этом. /no_think'''
    msgs=[dict(role='system',content=sysmsg),dict(role='user',content=q)]
    calls=[]
    for i in range(3):
        data=dict(model=MODEL,messages=msgs,temperature=0,max_tokens=160)
        if tools and i<2:data['tools']=tools
        r=client.post('chat/completions',json=data)
        r.raise_for_status()
        message=r.json()['choices'][0]['message']
        if not message.get('tool_calls'):break
        msgs.append(dict(role='assistant',content='',tool_calls=message['tool_calls']))
        for call in message['tool_calls']:
            f=call['function']
            assert f['name'] in {a['function']['name'] for a in tools}
            output=await tool(c,f['name'],json.loads(f['arguments']))
            calls.append(output)
            msgs.append(dict(role='tool',tool_call_id=call['id'],content=output['text']))
    return post_ainvoke(dict(label=label,question=q,prompt=prompt,resources=list(context),calls=calls,
        answer=message['content'].split('</think>')[-1].strip()))
async def run():
    (ROOT/'агент.jsonl').write_text('',encoding='utf-8')
    results={}
    async with Client(StdioTransport(command=sys.executable,args=['-B',str(server)])) as c:
        results['stdio']=await timings(c)
        schemas=[dict(type='function',function=dict(name=t.name,description=t.description,parameters=t.inputSchema)) for t in await c.list_tools()]
        results['tools']=schemas
        results['tests']=[]
        for name,cases in [('add',[dict(a=a,b=b) for a,b in [(4,9),(-7,2),('4','6'),('abc',2)]]),
                ('fahrenheit',[dict(celsius=25),dict(celsius=-300)]),
                ('get_weather',[dict(city=x) for x in ('Paris','PARIS','paris','Rome','Xyzpqpmissing987','')])]:
            for args in cases:
                results['tests'].append(await tool(c,name,args))
        context={str(r.uri):(await c.read_resource(r.uri))[0].text for r in await c.list_resources()}
        results['resources']=context
        save('протокол.json',results)
        for name in ['explain_topic','brief']:
            for topic in ['радуга','механизм внимания трансформера','???']:
                prompt=(await c.get_prompt(name,{'topic':topic})).messages[0].content.text
                await agent(c,name,'Тема для объяснения — '+topic,prompt,{},[])
        original=ROOT/'baseline'
        old={x.name:x.read_text(encoding='utf-8') for x in original.glob('*.md')}
        question='Какую экскурсию посетить в Париже и во сколько сбор?'
        for label,resources in [('исходные',old),('новые',context)]:
            await agent(c,label,question,'Консультируй по поездкам.',resources,schemas)
            await agent(c,label,'Какая погода в Paris?','Следуй шаблону сводки.',resources,schemas)
        for q in ['Сложи -7 и 16.','Переведи 25 °C в градусы Фаренгейта.','Сравни маршруты Парижа и Рима.']:
            await agent(c,'ассистент',q,'Помоги туристу.',context,schemas)
    with (LAB/'mcp.log').open('wb') as log:
        proc=subprocess.Popen([sys.executable,'-B',str(server),'http'],stdout=log,stderr=log)
        try:
            for i in range(160):
                if proc.poll() is not None:raise RuntimeError('Сервер не запустился')
                try:
                    with socket.create_connection(('127.0.0.1',8836),timeout=.5):break
                except OSError:await asyncio.sleep(.2)
            async with Client('http://127.0.0.1:8836/mcp') as c:results['http']=await timings(c)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    save('протокол.json',results)
    print(results['stdio'],results['http'])
if __name__=='__main__':asyncio.run(run())
