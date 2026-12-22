"""Отдельный замер для пунктов 6 и 7. Запускать только явно."""
import argparse
from datetime import datetime, timezone
from getpass import getpass
import json
import os
import sys
import time

from main import Record, inputs, instruction, schema
from providers import fallback, messages, route, giga_token

MODELS = ['liquid/lfm-3-1.7b:free', 'google/gemma-4-31b-it:free',
          'nvidia/nemotron-3.5-lightning:free']
SYSTEM = instruction.split(' Если есть слово')[0]
EXPECTED = [('B', 2, 'ламп'), ('A', 3, 'книг')]


def measure(key, models, repeats, giga, limit=1024, resume=False):
    from pathlib import Path
    name = 'gigachat' if giga else 'openrouter'
    suffix = '' if limit == 1024 else f'-{limit}'
    path = Path(__file__).with_name(name + suffix + '.json')
    log = dict(started=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               system=SYSTEM, schema=schema(), temperature=0, max_tokens=limit, trials=[])
    if not giga:
        log['require_parameters'] = True
    if resume and path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if any(old[k] != log[k] for k in ('system', 'schema', 'temperature', 'max_tokens')):
            raise SystemExit('Параметры старого опыта отличаются')
        old['resumed'] = log['started']
        log = old
        models = [m for m in models if not any(t['model'] == m for t in log['trials'])]
    for model in models:
        for i in range(repeats):
            for q, (category, count, stem) in zip(inputs, EXPECTED, strict=True):
                msgs = messages(q, SYSTEM, Record.model_json_schema())
                send = route(model, key, msgs, giga=giga, max_tokens=limit)
                attempts = fallback(send, schema(), Record)
                end = attempts[-1]
                ticket = end.get('result', {}).get('ticket')
                correct = bool(ticket and ticket['category'] == category
                               and ticket['item']['count'] == count
                               and ticket['item']['name'].casefold().startswith(stem))
                print(model, i+1, q, [(a['mode'], a.get('status'), a.get('error', 'OK'))
                                      for a in attempts], 'correct:', correct, flush=True)
                if end.get('status') in (401, 402, 403):
                    raise SystemExit('Провайдер отклонил доступ. Предыдущий журнал сохранён.')
                log['trials'].append(dict(model=model, repeat=i+1, question=q,
                                          expected=[category, count, stem],
                                          attempts=attempts, correct=correct))
                if end.get('status') == 429:
                    time.sleep(10)
                    break
                time.sleep(1)
    data = json.dumps(log, ensure_ascii=False, indent=2)
    if key in data:
        raise ValueError('Журнал содержит секрет. Файл не записан.')
    if path.exists() and not any('result' in t['attempts'][-1] for t in log['trials']):
        path = path.with_suffix('.errors.json')
    path.write_text(data + '\n', encoding='utf-8')
    print(path.name, 'OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('provider', choices=['openrouter', 'gigachat'])
    parser.add_argument('--repeats', type=int, choices=range(1, 4), default=2)
    parser.add_argument('--max-tokens', type=int, choices=[1024, 4096], default=1024)
    parser.add_argument('--resume', action='store_true', help='Добавить в журнал только новые модели')
    args = parser.parse_args()
    giga = args.provider == 'gigachat'
    env = 'GIGACHAT_CREDENTIALS' if giga else 'OPENROUTER_API_KEY'
    if giga and os.getenv('GIGACHAT_ACCESS_TOKEN'):
        env = 'GIGACHAT_ACCESS_TOKEN'
    token = (os.getenv(env) or (getpass(env + ' > ') if sys.stdin.isatty()
                                else sys.stdin.readline())).strip()
    if not token:
        raise SystemExit('Пустой ключ')
    if env == 'GIGACHAT_CREDENTIALS':
        token = giga_token(token)
    defaults = MODELS if args.max_tokens == 1024 else [MODELS[0], MODELS[2]]
    names = ['GigaChat-2', 'GigaChat-2-Pro'] if giga else os.getenv('OPENROUTER_MODELS', ','.join(defaults)).split(',')
    measure(token, [n.strip() for n in names], args.repeats, giga, args.max_tokens, args.resume)
