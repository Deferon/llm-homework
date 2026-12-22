"""Явный запуск облачных измерений по тем же 15 вопросам, что в локальном тесте."""
import argparse
import getpass
import json
import os
from pathlib import Path
import time
import httpx
from giga_auth import giga_token, giga_tls

ROOT = Path(__file__).resolve().parent
MODELS = {'giga': 'GigaChat-2-Pro', 'liquid': 'liquid/lfm-3-1.7b:free',
          'nemotron': 'nvidia/nemotron-3.5-lightning:free'}
URL = {'giga': 'https://api.giga.chat/v1/chat/completions',
       'or': 'https://openrouter.ai/api/v1/chat/completions'}


def ask(client, service, model, q):
    data = dict(model=model, temperature=0, max_tokens=4096,
                messages=[{'role': 'user', 'content': q}])
    if service == 'or':
        if not model.endswith(':free'):
            raise ValueError('Ожидается бесплатная модель')
        data['provider'] = {'max_price': {'prompt': 0, 'completion': 0, 'request': 0}}
        if model == MODELS['nemotron']:
            data['reasoning'] = {'enabled': False}
    started = time.perf_counter()
    try:
        res = client.post(URL[service], json=data)
        seconds = round(time.perf_counter()-started, 3)
        if res.status_code != 200:
            return dict(error=res.status_code, seconds=seconds)
        obj = res.json()
        if 'error' in obj:
            return dict(error=obj['error'].get('code', 'provider'), seconds=seconds)
        choice = obj['choices'][0]
        answer = (choice['message'].get('content') or '').strip()
        usage = obj.get('usage', {})
        row = dict(seconds=seconds, length=len(answer), answer=answer,
                   stop=choice.get('finish_reason'), actual_model=obj.get('model'),
                   provider=obj.get('provider'), tokens={k: usage.get(k) for k in
                   ('prompt_tokens','completion_tokens','total_tokens','cost')})
        if not answer:
            row['error'] = 'empty'
        return row
    except (httpx.HTTPError, ValueError, KeyError, IndexError) as err:
        return dict(error=type(err).__name__, seconds=round(time.perf_counter()-started,3))


def run(service, retry):
    env = 'GIGACHAT_CREDENTIALS' if service == 'giga' else 'OPENROUTER_API_KEY'
    key = (os.getenv(env) or getpass.getpass('Input SESSION > ')).strip()
    if not key:
        raise SystemExit('Ключ не введён')
    token = giga_token(key) if service == 'giga' else key
    qs = json.loads((ROOT/'вопросы.json').read_text('utf-8-sig'))
    assert len(qs) == 15
    with httpx.Client(headers={'Authorization':'Bearer '+token}, timeout=110,
                      trust_env=False, follow_redirects=False,
                      verify=giga_tls() if service=='giga' else True) as client:
        if service=='or':
            info=client.get('https://openrouter.ai/api/v1/key').raise_for_status().json()['data']
            print('Free requests remaining:',(info.get('free_model_daily_requests') or {}).get('remaining'),flush=True)
        for name, model in MODELS.items():
            if (name=='giga') != (service=='giga'):
                continue
            path = ROOT/f'сравнение-{name}.json'
            rows = json.loads(path.read_text('utf-8')) if path.exists() else []
            done = {r['id']:r for r in rows}
            for i, question in enumerate(qs):
                prev = done.get(i)
                if prev and not (retry and 'error' in prev):
                    continue
                row = dict(id=i, model=model, service='GigaChat' if service=='giga' else 'OpenRouter',
                           **ask(client, service, model, question))
                if prev:
                    row['prior'] = prev.get('prior', []) + [prev['error']]
                print(name,i,row.get('error','OK'),row['seconds'],flush=True)
                if row.get('error') in (401,402,403):
                    raise SystemExit('Нет доступа или исчерпан лимит')
                done[i] = row
                content = json.dumps([done[j] for j in sorted(done)],ensure_ascii=False,indent=2)
                if key in content or token in content:
                    raise SystemExit('Чувствительные данные в ответе')
                tmp = path.with_suffix('.tmp')
                tmp.write_text(content,encoding='utf-8')
                tmp.replace(path)
                if row.get('error') == 400:
                    break
                if row.get('error') == 429:
                    time.sleep(8)
                if i>=2 and all(done[j].get('error')==429 for j in range(i-2,i+1)):
                    break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('service',choices=['giga','or'])
    parser.add_argument('--retry',action='store_true',help='Повторить только неудачные вызовы')
    args=parser.parse_args()
    run(args.service,args.retry)
