"""Расширение учебного MCP-сервера. Файлы читаются только по фиксированным именам."""
from pathlib import Path
import sys,requests
from fastmcp import FastMCP
root=Path(__file__).parent
server=FastMCP('Городской помощник')
@server.prompt()
def explain_topic(topic:str)->str:
    """Объяснение для новичка."""
    return f'Объясни простыми словами тему «{topic}». Приведи пример.'
@server.prompt()
def brief(topic:str)->str:
    """Строгий формат вместо свободного изложения."""
    return f'Дай определение темы «{topic}» одним предложением до 18 слов. Если тема бессмысленна, попроси уточнить.'
def read(name):return (root/'ресурсы'/name).read_text(encoding='utf-8')
@server.resource('entry-weather-example://weather-letter',mime_type='text/markdown')
def letter()->str:return read('погода.md')
@server.resource('info-excursion://Paris-trips',mime_type='text/markdown')
def paris()->str:return read('Париж.md')
@server.resource('info-excursion://Rome-trips',mime_type='text/markdown')
def rome()->str:return read('Рим.md')
@server.tool()
def add(a:int,b:int)->int:
    """Сложить два целых числа, включая отрицательные."""
    return a+b
@server.tool()
def fahrenheit(celsius:float)->float:
    """Перевести градусы Цельсия в градусы Фаренгейта."""
    if not -273.15<=celsius<=1e5:raise ValueError('Неверная температура')
    return round(celsius*1.8+32,2)
@server.tool()
def get_weather(city:str)->str:
    """Запросить температуру и скорость ветра. Название города латиницей."""
    city=city.strip()
    if not city or len(city)>80:return 'Уточните название города'
    try:
        g=requests.get('https://geocoding-api.open-meteo.com/v1/search',params=dict(name=city,count=1),timeout=10)
        g.raise_for_status()
        places=g.json().get('results')
        if not places:return 'Город не найден'
        point=places[0]
        r=requests.get('https://api.open-meteo.com/v1/forecast',params=dict(latitude=point['latitude'],longitude=point['longitude'],current_weather=True),timeout=10)
        r.raise_for_status()
        x=r.json()['current_weather']
        return f"{point['name']}, {x['time']} UTC. {x['temperature']} °C, ветер {x['windspeed']} км/ч"
    except requests.Timeout:return 'Превышено время ожидания'
    except (requests.RequestException,KeyError,ValueError,TypeError):return 'Погода недоступна'
if __name__=='__main__':
    if 'http' in sys.argv:server.run(transport='streamable-http',host='127.0.0.1',port=8836,show_banner=False)
    else:server.run(transport='stdio',show_banner=False)
