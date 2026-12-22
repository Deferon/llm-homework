"""Строгая схема → JSON-объект → текст. Авторизация остаётся в памяти."""
import json
import os
import time
import ssl
import hashlib
import uuid
from functools import lru_cache

import httpx
from pydantic import ValidationError


@lru_cache(maxsize=1)
def giga_tls():
    """Доверие к сертификатам Минцифры только для двух узлов GigaChat."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    for kind, fingerprint in [
        ('root', 'd26d2d0231b7c39f92cc738512ba54103519e4405d68b5bd703e9788ca8ecf31'),
        ('sub', 'bbbde2103e790b999ec62bd03cf625a5a2e7c316e10afe6a490eedead8b3fd9b'),
    ]:
        url = f'https://gu-st.ru/content/lending/russian_trusted_{kind}_ca_pem.crt'
        cert = httpx.get(url, timeout=20, trust_env=False).raise_for_status()
        der = ssl.PEM_cert_to_DER_cert(cert.text)
        if hashlib.sha256(der).hexdigest() != fingerprint:
            raise RuntimeError('Сертификат изменился, проверьте его по инструкции GigaChat')
        ctx.load_verify_locations(cadata=der)
    return ctx


def giga_token(credentials):
    """Ключ авторизации физлица обменивается на временный токен."""
    response = httpx.post('https://ngw.devices.sberbank.ru:9443/api/v2/oauth',
                          headers={'RqUID': str(uuid.uuid4()), 'Authorization': 'Basic ' + credentials},
                          data={'scope': 'GIGACHAT_API_PERS'}, timeout=30, trust_env=False,
                          follow_redirects=False, verify=giga_tls())
    if not response.is_success:
        raise SystemExit(f'GigaChat OAuth, HTTP {response.status_code}')
    return response.json()['access_token']


def giga_options(options):
    """В GigaChat v1 поля schema и strict находятся прямо в response_format."""
    fmt = options.get('response_format', {})
    if fmt.get('type') != 'json_schema':
        return options
    schema = fmt['json_schema']
    return {'response_format': {'type': 'json_schema', 'schema': schema['schema'],
                                'strict': schema['strict']}}


def fallback(send, spec, cls):
    """Проверяем каждый ответ. Ошибки сети, доступа и квоты смена формата не решит."""
    attempts = []
    formats = [('json_schema', {'response_format': spec}),
               ('json_object', {'response_format': {'type': 'json_object'}}),
               ('text', {})]
    for mode, options in formats:
        row = {'mode': mode}
        attempts.append(row)
        try:
            reply = send(options)
            if isinstance(reply, tuple):
                reply, info = reply
                row.update(info)
                if 'error' in row:
                    if row.get('message') == 'No such model':
                        break
                    if row['status'] in (400, 404, 422):
                        continue
                    break
            raw = (reply or '').strip()
            cleaned = raw.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
            if raw != cleaned:
                row['removed_fence'] = True
            row['result'] = cls.model_validate_json(cleaned).model_dump()
            break
        except ValidationError as exc:
            row.update(error='ValidationError', issues=[
                {'field': '.'.join(map(str, e['loc'])), 'type': e['type']}
                for e in exc.errors(include_input=False)])
        except httpx.RequestError as exc:
            row['error'] = type(exc).__name__
            break
        except (NotImplementedError, ValueError) as exc:
            # check.py имитирует отсутствие режима, локальный сервер возвращает ValueError.
            row['error'] = type(exc).__name__
    return attempts


def messages(question, system, spec):
    return [{'role': 'system', 'content': system + ' Верни только JSON по схеме без Markdown. '
             + json.dumps(spec, ensure_ascii=False)},
            {'role': 'user', 'content': question}]


def route(name, key, msgs, *, giga=False, max_tokens=1024):
    """Отправляем только синтетический заказ и схему. Для OpenRouter цена ограничена нулём."""
    if giga:
        url = 'https://api.giga.chat/v1/chat/completions'
        extra = {}
    else:
        if not name.endswith(':free'):
            raise ValueError('Укажите бесплатную модель OpenRouter с суффиксом :free')
        url = 'https://openrouter.ai/api/v1/chat/completions'
        extra = {'provider': {'require_parameters': True,
                              'max_price': {'prompt': 0, 'completion': 0, 'request': 0}}}

    def send(options):
        context = giga_tls() if giga else True
        if giga:
            options = giga_options(options)
        start = time.perf_counter()
        response = httpx.post(url, headers={'Authorization': 'Bearer ' + key},
                              json={'model': name, 'messages': msgs, 'temperature': 0,
                                    'max_tokens': max_tokens, **options, **extra},
                              timeout=75, verify=context, trust_env=False, follow_redirects=False)
        info = {'seconds': round(time.perf_counter() - start, 3), 'status': response.status_code}
        try:
            data = response.json()
        except ValueError:
            return '', dict(info, error='NonJSONResponse')
        if not response.is_success or data.get('error'):
            err = data.get('error') or {}
            if not isinstance(err, dict):
                err = {}
            msg = str(err.get('message') or data.get('message') or 'Ошибка API').replace(key, '[скрыто]')
            return '', dict(info, error='API', message=msg[:190], code=err.get('code'))
        choice = (data.get('choices') or [{}])[0]
        msg = choice.get('message') or {}
        usage = data.get('usage') or {}
        info.update(model=data.get('model', name), provider=data.get('provider'),
                    finish=choice.get('finish_reason'), cost=usage.get('cost'),
                    completion_tokens=usage.get('completion_tokens'))
        reply = msg.get('content') or ''
        if not isinstance(reply, str):
            return '', dict(info, error='UnexpectedContent')
        return reply.replace(key, '[скрыто]'), info
    return send


def cloud(question, system, spec):
    if os.getenv('RUN_CLOUD') != '1':
        return
    msgs = messages(question, system, spec)
    if os.getenv('OPENROUTER_API_KEY'):
        for name in os.environ['OPENROUTER_MODELS'].split(','):
            yield name.strip(), route(name.strip(), os.environ['OPENROUTER_API_KEY'], msgs)
    if os.getenv('GIGACHAT_ACCESS_TOKEN'):
        yield 'GigaChat-2', route('GigaChat-2', os.environ['GIGACHAT_ACCESS_TOKEN'], msgs, giga=True)
