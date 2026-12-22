import ssl
import hashlib
import uuid
from functools import lru_cache

import httpx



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
