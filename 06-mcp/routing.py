"""Повтор проблемных запросов после отбора ресурсов по намерению пользователя."""
from main import *
async def run_again():
    path=ROOT/'агент.jsonl'
    old=[json.loads(s) for s in path.read_text('utf-8').splitlines() if json.loads(s)['label']!='отбор']
    path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in old),encoding='utf-8')
    data=json.loads((ROOT/'протокол.json').read_text('utf-8'))
    async with Client(StdioTransport(command=sys.executable,args=['-B',str(server)])) as c:
        routes={uri:('Рим. ' if 'rome' in uri.lower() else 'Париж. ')+text for uri,text in data['resources'].items() if uri.startswith('info-excursion')}
        for q in ['Какую экскурсию посетить в Париже и во сколько сбор?','Сравни маршруты Парижа и Рима.']:
            prompt='Укажи название экскурсии и точное время только для запрошенных городов. Для ответа используй дословные сведения из маршрута.'
            print(await agent(c,'отбор',q,prompt,routes,[]))
if __name__=='__main__':asyncio.run(run_again())
