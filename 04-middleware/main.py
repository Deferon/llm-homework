"""Бронирование времени в учебном календаре. Все изменения только в памяти процесса."""
from common import *
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import dynamic_prompt, wrap_model_call, wrap_tool_call
from langchain_openai import ChatOpenAI
from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

class CustomState(AgentState):
    topic:str
    minutes:int
    style:str
    allow_booking:bool
events=[]
calendar={}
@tool
def duration(runtime:ToolRuntime)->str:
    """Прочитать длительность текущей темы из учебного каталога."""
    topic=runtime.state['topic']
    return f"{topic} — { {'MCP':101,'RAG':140}[topic]} мин записей."
@tool
def reserve(day:str,runtime:ToolRuntime)->str:
    """Записать в учебный календарь один блок на указанный день."""
    s=runtime.state
    calendar[day]=(s['topic'],s['minutes'])
    return f"Создано занятие на {day}, тема {s['topic']}, {s['minutes']} мин."
@dynamic_prompt
def persona(request):
    s=request.state
    prompt=f"Ты тьютор. Тема {s['topic']}, блок {s['minutes']} минут. "+(
        "Ответь одной короткой строкой." if s['style']=='кратко' else "Ответь двумя нумерованными пунктами с советом.")+(
        " Для времени записей вызывай duration, для бронирования reserve ровно один раз. После ответа инструмента подведи итог. При отказе остановись." if s['allow_booking'] else " Бронь пока выключена. Длительность узнай через duration.")+" /no_think"
    events.append({'system':prompt})
    return prompt
@wrap_model_call
def permissions(req,handler):
    tools=[t for t in req.tools if t.name=='duration' or req.state['allow_booking']]
    events.append({'available':[t.name for t in tools]})
    return handler(req.override(tools=tools))
@wrap_tool_call
def consent(req,handler):
    call=req.tool_call
    s=req.state
    if call['name']=='reserve':
        decision=interrupt({'действие':call['args'],'тема':s['topic'],'минуты':s['minutes']})
        if decision!='да' or not s['allow_booking']:
            return ToolMessage('Отменено. Не повторяй запрос.',tool_call_id=call['id'])
    return handler(req)
def run():
    model=ChatOpenAI(base_url=str(client.base_url),api_key='local',model=MODEL,temperature=0,max_tokens=260)
    agent=create_agent(model,[duration,reserve],state_schema=CustomState,
        middleware=[persona,permissions,consent],checkpointer=InMemorySaver())
    cfg={'configurable':{'thread_id':'class-5'},'recursion_limit':14}
    dialogue=[]
    for q,changes,accept in [
        ('Сколько минут записей по текущей теме?',dict(topic='MCP',minutes=45,style='кратко',allow_booking=False),None),
        ('Могу уже забронировать время?',{},None),
        ('Напомни длительность и дай совет.',dict(style='подробно'),None),
        ('Забронируй занятие в понедельник.',dict(allow_booking=True),'нет'),
        ('Забронируй занятие во вторник.',{},'да'),
        ('Что у меня запланировано и на сколько минут?',dict(style='кратко',allow_booking=False),None)]:
        events.clear()
        before=len(agent.get_state(cfg).values.get('messages',[]))
        res=agent.invoke(dict(messages=[('user',q)],**changes),cfg)
        pause=[]
        if res.get('__interrupt__'):
            pause=[x.value for x in res['__interrupt__']]
            assert accept in ('да','нет')
            if accept=='да': assert not calendar
            res=agent.invoke(Command(resume=accept),cfg)
        log=dict(question=q,settings={k:res[k] for k in ('topic','minutes','style','allow_booking')},events=events.copy(),
            interrupt=pause,decision=accept,calendar=calendar.copy(),
            messages=[dict(role=m.type,text=m.content,calls=getattr(m,'tool_calls',[])) for m in res['messages'][before:]])
        dialogue.append(log)
        save('диалог.json',dialogue)
        print(q,log['messages'][-1]['text'])
    assert len(calendar)==1 and sum(bool(x['interrupt']) for x in dialogue)==2
    assert any(m['role']=='tool' and '101' in m['text'] for x in dialogue for m in x['messages'])
if __name__=='__main__':run()
