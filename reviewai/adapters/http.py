"""Guarded client for official APIs.

Only fixed API hosts declared by an adapter are ever contacted; the user's URL is never fetched.
Protections: DNS must resolve only to public addresses, redirects are refused, responses are
size-capped, timeouts are short, and 403/429 stop the run immediately with an honest message.
"""
import asyncio
import ipaddress
import json
import socket

import httpx

from .base import SourceError

USER_AGENT = 'ReviewIntelligenceAI/1.0'
MAX_BYTES = 2_000_000
TIMEOUT = httpx.Timeout(15.0)


async def public_addresses(host):
    """Raise SourceError unless every DNS answer for `host` is a global (public) address."""
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, host, 443, type=socket.SOCK_STREAM)
    except OSError:
        raise SourceError(f'Не удалось разрешить адрес {host}. Проверьте соединение.', retryable=True) from None
    addresses = {ipaddress.ip_address(info[4][0]) for info in infos}
    if not addresses or any(not address.is_global for address in addresses):
        raise SourceError('DNS указывает на непубличный адрес; запрос заблокирован.')


async def fetch_json(url, params, *, allowed_hosts, client=None, resolver=None, retries=2):
    host = httpx.URL(url).host
    if host not in allowed_hosts:
        raise RuntimeError('Host is not allowed for this adapter')  # programming error, not user input
    check = resolver or public_addresses
    for attempt in range(retries + 1):
        await check(host)
        owned = client is None
        http = client or httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, trust_env=False,
                                           headers={'User-Agent': USER_AGENT})
        try:
            async with http.stream('GET', url, params=params) as response:
                status = response.status_code
                if status in (403, 429):
                    raise SourceError(f'Площадка ответила HTTP {status}: доступ ограничен. Сбор остановлен, повторять не будем.')
                if response.is_redirect:
                    raise SourceError('Неожиданное перенаправление API заблокировано.')
                if status >= 500:
                    if attempt < retries:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    raise SourceError(f'Сервис временно недоступен (HTTP {status}).', retryable=True)
                if status != 200:
                    raise SourceError(f'Ошибка API (HTTP {status}).')
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        raise SourceError('Ответ сервиса превысил допустимый размер.')
            try:
                return json.loads(body)
            except (ValueError, RecursionError):
                raise SourceError('Сервис вернул некорректный ответ.') from None
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt < retries:
                await asyncio.sleep(2 ** attempt)
                continue
            raise SourceError('Ошибка сети при обращении к сервису.', retryable=True) from None
        finally:
            if owned:
                await http.aclose()
    raise SourceError('Сервис не ответил после повторных попыток.', retryable=True)
