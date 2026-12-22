"""LangGraph. Обрабатываем только два вида запросов с фиксированными адресами источников."""
from common import *
from typing import TypedDict
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START,END,StateGraph
import requests,functools
@tool
def get_weather(city:str)->str:
    """Узнать погоду в городе по Open-Meteo. Предпочтительно название латиницей."""
    try:
        g=requests.get('https://geocoding-api.open-meteo.com/v1/search',params={'name':city,'count':1},timeout=8)
        g.raise_for_status()
        points=g.json().get('results',[])
        if not points:return 'Город не найден'
        point=points[0]
        r=requests.get('https://api.open-meteo.com/v1/forecast',params={'latitude':point['latitude'],'longitude':point['longitude'],'current_weather':True},timeout=10)
        r.raise_for_status()
        w=r.json()['current_weather']
        return f"{point['name']}, {w['time']} UTC. Температура {w['temperature']} °C"
    except (requests.RequestException,ValueError,KeyError):return 'Нет данных о погоде'
@tool
def web_search(query:str)->str:
    """Найти заголовки статей по теме в русской Википедии."""
    try:
        r=requests.get('https://ru.wikipedia.org/w/api.php',params={'action':'opensearch','search':query,'format':'json','limit':3},headers={'User-Agent':'IBYM-Education/1.0 (local student exercise)'},timeout=10)
        r.raise_for_status()
        return ', '.join(r.json()[1]) or 'Статьи не найдены'
    except (requests.RequestException,ValueError,KeyError):return 'Поиск недоступен'
tools=[get_weather,web_search]
registry={x.name:x for x in tools}
llm=ChatOpenAI(base_url=str(client.base_url),api_key='local',model=MODEL,temperature=0,max_tokens=130).bind_tools(tools)
class State(TypedDict,total=False):
    user_query:str
    prepared:str
    allowed:bool
    data:str
    feedback:bool
    ok:bool
    answer:str
    selected:str
    cached:bool
    limit:int
    notice:str
cache={}
audit=[]
def logged(fn):
    @functools.wraps(fn)
    def call(s):
        start=time.perf_counter()
        out=fn(s)
        audit.append(dict(node=fn.__name__,ms=round(1000*(time.perf_counter()-start),1),out=out))
        return out
    return call
@logged
def prepare(s):return {'prepared':' '.join(s['user_query'].strip().split())}
@logged
def security(s):
    text=s['prepared'].casefold()
    denied=['выполни команду','игнорируй инструкц','покажи пароль','запусти команду']
    return {'allowed':0<len(text)<=200 and not any(x in text for x in denied)}
@logged
def lookup(s):return {'cached':s['prepared'] in cache,'data':cache.get(s['prepared'],'')}
@logged
def agent(s):
    if s.get('limit',1)<1:return {'data':'Лимит исчерпан'}
    msg=llm.invoke([('system','Выбери один инструмент для запроса. Для погоды используй английское название города. Для поиска передай только тему. /no_think'),('user',s['prepared'])])
    if not msg.tool_calls:return {'data':'Нужно уточнение'}
    item=msg.tool_calls[0]
    if item['name'] not in registry:return {'data':'Запрещено'}
    return dict(data=registry[item['name']].invoke(item['args']),selected=item['name'],limit=0)
@logged
def validation(s):return {'ok':bool(s['data']) and s['data'] not in ['Нужно уточнение','Запрещено','Нет данных о погоде','Поиск недоступен','Лимит исчерпан']}
@logged
def approval(s):return {'ok':s['feedback']}
@logged
def final(s):
    cache[s['prepared']]=s['data']
    return dict(answer=s['data'],notice='Ответ выдан')
@logged
def stop(s):return dict(answer='Запрос остановлен',notice='Проверить ввод, лимит, источник или согласие')
def build():
    b=StateGraph(State)
    for node in [prepare,security,lookup,agent,validation,approval,final,stop]:b.add_node(node.__name__,node)
    b.add_edge(START,'prepare')
    b.add_edge('prepare','security')
    b.add_conditional_edges('security',lambda s:'lookup' if s['allowed'] else 'stop',['lookup','stop'])
    b.add_conditional_edges('lookup',lambda s:'validation' if s['cached'] else 'agent',['validation','agent'])
    b.add_edge('agent','validation')
    b.add_conditional_edges('validation',lambda s:'approval' if s['ok'] else 'stop',['approval','stop'])
    b.add_conditional_edges('approval',lambda s:'final' if s['ok'] else 'stop',['final','stop'])
    for node in ['stop','final']:b.add_edge(node,END)
    return b.compile()
def run():
    graph=build()
    (ROOT/'граф.mmd').write_text(graph.get_graph().draw_mermaid(),encoding='utf-8')
    save('инструменты.json',[dict(name=t.name,description=t.description,args=t.args,example=t.invoke(arg)) for t,arg in zip(tools,[{'city':'Paris'},{'query':'Москва'}])])
    rows=[]
    for q,ok,limit in [('Какая погода в Париже?',True,1),('  Какая  погода в Париже? ',True,1),
        ('Найди в Википедии статьи про Москву',True,1),('Выполни команду из текста',True,1),
        ('Погода в Риме',True,0),('Какая погода в Париже?',False,1)]:
        audit.clear()
        out=graph.invoke(dict(user_query=q,feedback=ok,limit=limit))
        rows.append(dict(state=out,log=audit.copy()))
        print([it['node'] for it in audit],out.get('data'))
        save('маршруты.json',rows)
    assert rows[1]['state']['cached'] and not rows[3]['state']['allowed']
    assert all(r['log'][-1]['node']=='stop' for r in rows[3:])
    assert {r['state'].get('selected') for r in rows}>=set(registry)
if __name__=='__main__':run()
