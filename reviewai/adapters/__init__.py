"""Registry of review sources.

To add a platform: create a module with an Adapter subclass and append an instance to ADAPTERS.
Order matters only when two adapters claim overlapping hosts; the first match wins.
"""
import ipaddress
import re
from urllib.parse import urlsplit

from .base import Adapter, Collection, SourceError
from .hackernews import HackerNewsAdapter
from .steam import SteamAdapter
from .unsupported import ImportOnly
from .youtube import YouTubeAdapter

ADAPTERS = [
    YouTubeAdapter(),
    SteamAdapter(),
    HackerNewsAdapter(),
    # Recognised, not collected: a clear message and a file upload instead.
    ImportOnly('vk', 'VK', ('vk.com', 'vk.ru'), 'VK пока не поддерживается. Загрузите файл CSV, JSON или TXT.'),
    ImportOnly('google_maps', 'Google Maps', ('maps.google.com', 'google.com', 'maps.app.goo.gl', 'goo.gl'),
               'Google Maps пока не поддерживается. Загрузите файл CSV, JSON или TXT.'),
    ImportOnly('app_store', 'App Store', ('apps.apple.com', 'itunes.apple.com'),
               'App Store пока не поддерживается. Загрузите файл CSV, JSON или TXT.'),
    ImportOnly('reddit', 'Reddit', ('reddit.com',),
               'Reddit пока не поддерживается. Загрузите файл CSV, JSON или TXT.'),
    ImportOnly('kaspi', 'Kaspi.kz', ('kaspi.kz',),
               'Площадка не отдаёт отзывы по открытому API. Выгрузите их в CSV или JSON и загрузите файл.'),
    ImportOnly('2gis', '2GIS', ('2gis.kz', '2gis.ru', '2gis.com'),
               'Площадка не отдаёт отзывы по открытому API. Выгрузите их в CSV или JSON и загрузите файл.'),
    ImportOnly('wildberries', 'Wildberries', ('wildberries.ru', 'wildberries.kz'),
               'Площадка не отдаёт отзывы по открытому API. Выгрузите их в CSV или JSON и загрузите файл.'),
    ImportOnly('ozon', 'Ozon', ('ozon.ru', 'ozon.kz'),
               'Площадка не отдаёт отзывы по открытому API. Выгрузите их в CSV или JSON и загрузите файл.'),
    ImportOnly('amazon', 'Amazon', ('amazon.com', 'amazon.co.uk', 'amazon.de', 'amazon.fr', 'amazon.co.jp', 'amazon.ca', 'amazon.in'),
               'Площадка не отдаёт отзывы по открытому API. Выгрузите их в CSV или JSON и загрузите файл.'),
]

BY_KEY = {adapter.key: adapter for adapter in ADAPTERS}
assert len(BY_KEY) == len(ADAPTERS), 'adapter keys must be unique'

SOURCE_INFO = {a.key: {'name': a.name, 'mode': a.mode, 'reason': a.reason} for a in ADAPTERS}


def find_adapter(host):
    return next((a for a in ADAPTERS if any(host == h or host.endswith('.' + h) for h in a.hosts)), None)


def identify(url):
    if not isinstance(url, str) or len(url) > 2048 or re.search(r'[\s\\\x00-\x1f]', url):
        raise ValueError('Некорректная ссылка.')
    try:
        parts = urlsplit(url)
        host = (parts.hostname or '').lower().rstrip('.')
        port = parts.port
    except ValueError:
        raise ValueError('Некорректный адрес или порт.') from None
    if parts.scheme not in ('https', 'http') or parts.username or parts.password or port not in (None, 80, 443):
        raise ValueError('Разрешены только HTTP(S)-ссылки без пароля и нестандартного порта.')
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError('Ссылки на IP-адреса запрещены.')
    if not host or host == 'localhost' or host.endswith(('.local', '.internal')):
        raise ValueError('Внутренние адреса запрещены.')
    adapter = find_adapter(host)
    if adapter is None:
        raise ValueError('Площадка не поддерживается. Используйте CSV, JSON, TXT или ручной ввод.')
    base = {'source': adapter.key, 'name': adapter.name, 'mode': adapter.mode, 'reason': adapter.reason, 'kind': adapter.kind,
            'title_hint': None}
    if adapter.mode != 'api':
        return {**base, 'url': url, 'identifier': None, 'video_id': None}
    identifier = adapter.identify(parts)
    return {**base, 'url': adapter.canonical(identifier), 'identifier': identifier, 'title_hint': adapter.title_hint(parts),
            'video_id': identifier if adapter.key == 'youtube' else None}


__all__ = ['ADAPTERS', 'BY_KEY', 'SOURCE_INFO', 'identify', 'find_adapter', 'Adapter', 'Collection', 'SourceError']
