import asyncio
import csv
import hashlib
import io
import ipaddress
import json
import re
import socket
import time
import unicodedata
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

import httpx

# Platform registry lives in reviewai.adapters; these names stay importable from here for existing callers.
from .adapters import SOURCE_INFO, identify  # noqa: F401
from .adapters.base import SourceError  # noqa: F401


def text_hash(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def parse_import(content, filename, limit):
    try:
        value = content.decode('utf-8-sig')
    except UnicodeDecodeError:
        raise ValueError('Файл должен быть в UTF-8.') from None
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext == 'json':
        try:
            rows = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError('Некорректный JSON.') from None
        except RecursionError:
            raise ValueError('JSON слишком глубоко вложен.') from None
        if isinstance(rows, dict):
            rows = rows.get('reviews')
        if not isinstance(rows, list):
            raise ValueError('JSON должен содержать массив текстов или объектов с полем text.')
    elif ext == 'csv':
        try:
            dialect = csv.Sniffer().sniff(value[:8192], delimiters=',;\t')
        except csv.Error:
            dialect = csv.excel
        rows = csv.DictReader(io.StringIO(value), dialect=dialect)
    elif ext == 'txt':
        rows = value.splitlines()
    else:
        raise ValueError('Поддерживаются CSV, JSON и TXT.')
    result, seen, skipped = [], set(), 0
    # CSV is read lazily; the loop stops as soon as the limit is exceeded, so the file is never materialized as a list.
    for number, row in enumerate(rows, 1):
        if number > limit:
            raise ValueError(f'Не более {limit} строк за импорт; разделите файл.')
        if isinstance(row, str):
            row = {'text': row}
        if not isinstance(row, dict) or not isinstance(row.get('text'), str):
            raise ValueError(f'Строка {number}: необходимо строковое поле text.')
        text = row['text'].strip()
        if not text:
            skipped += 1
            continue
        if len(text) > 10000 or '\x00' in text:
            raise ValueError(f'Строка {number}: текст слишком длинный или содержит нулевой символ.')
        fingerprint = text_hash(text)
        if fingerprint in seen:
            skipped += 1
            continue
        seen.add(fingerprint)
        try:
            rating = float(row['rating']) if row.get('rating') not in (None, '') else None
            likes = int(row.get('likes') or 0)
            if (rating is not None and not 1 <= rating <= 5) or not 0 <= likes <= 10**10:
                raise ValueError()
            published = row.get('published') or row.get('date') or None
            if published:
                parsed = datetime.fromisoformat(str(published).replace('Z', '+00:00'))
                published = parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat()
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f'Строка {number}: проверьте rating (1–5), likes и дату ISO 8601.') from None
        result.append({'external_id': fingerprint, 'text': text, 'rating': rating, 'likes': likes,
                       'published': published, 'author': str(row.get('author') or '')[:200], 'parent_id': None})
    if not result:
        raise ValueError('В файле нет непустых текстов.')
    return result, {'received': number, 'unique': len(result), 'duplicates_or_empty': skipped, 'complete': True, 'scope': 'Импортированный файл'}


class YouTube:
    def __init__(self, key, db, budget, limit, client=None):
        self.key, self.db, self.budget, self.limit = key, db, budget, limit
        self.client = client
        self.metadata = {}
        self.info = {'received': 0, 'complete': False, 'scope': 'Доступные публичные комментарии YouTube', 'api_requests': 0}

    async def request(self, endpoint, params):
        # The user URL is NEVER fetched. Only these fixed API methods are reachable;
        # redirects/proxies are disabled and all DNS answers must be public.
        if endpoint not in ('videos', 'commentThreads', 'comments'):
            raise ValueError('Unknown API method')
        if not self.key:
            raise SourceError('Не настроен YOUTUBE_API_KEY. Добавьте ключ на сервере или импортируйте комментарии.')
        if not self.client:
            try:
                addresses = await asyncio.to_thread(socket.getaddrinfo, 'www.googleapis.com', 443, type=socket.SOCK_STREAM)
            except OSError:
                raise SourceError('Не удалось разрешить DNS YouTube API. Проверьте интернет-соединение.', retryable=True) from None
            if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
                raise SourceError('DNS API указывает на непубличный адрес; запрос заблокирован.')
        for attempt in range(3):
            day = datetime.now(timezone.utc).date().isoformat()
            if not self.db.reserve_quota(day, self.budget):
                raise SourceError('Достигнут дневной бюджет API этого сервиса (UTC). Это не остаток квоты Google.', retryable=True)
            self.info['api_requests'] += 1
            try:
                async with httpx.AsyncClient(timeout=25, follow_redirects=False, trust_env=False) as own:
                    response = await (self.client or own).get('https://www.googleapis.com/youtube/v3/' + endpoint,
                                                              params={**params, 'key': self.key})
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < 2:
                        await asyncio.sleep(min(8, 2 ** attempt))
                        continue
                    raise SourceError('YouTube временно недоступен или ограничил частоту запросов.', retryable=True)
                if response.is_redirect:
                    raise SourceError('Неожиданное перенаправление API заблокировано.')
                try:
                    payload = response.json()
                except ValueError:
                    raise SourceError('YouTube вернул некорректный ответ.', retryable=True) from None
                if response.status_code != 200:
                    errors = payload.get('error', {}).get('errors', [])
                    reason = errors[0].get('reason', '') if errors else ''
                    messages = {'commentsDisabled': 'Комментарии к видео отключены.', 'quotaExceeded': 'Квота YouTube API исчерпана.',
                                'videoNotFound': 'Видео не найдено или недоступно.', 'keyInvalid': 'Неверный YouTube API-ключ.',
                                'forbidden': 'API запретил доступ. Проверьте права и ограничения ключа.',
                                'accessNotConfigured': 'YouTube Data API не включён в проекте Google Cloud.'}
                    # Never echo upstream messages/URLs: they may contain credentials.
                    raise SourceError(messages.get(reason, f'Ошибка доступа YouTube API (HTTP {response.status_code}).'))
                await asyncio.sleep(.12)
                return payload
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == 2:
                    raise SourceError('Ошибка сети при обращении к YouTube.', retryable=True) from None
                await asyncio.sleep(2 ** attempt)

    @staticmethod
    def item(raw, parent=None):
        snippet = raw['snippet']
        return {'external_id': raw['id'], 'text': snippet.get('textOriginal') or snippet.get('textDisplay', ''),
                'author': snippet.get('authorDisplayName', ''), 'likes': snippet.get('likeCount', 0),
                'published': snippet.get('publishedAt'), 'parent_id': parent, 'rating': None}

    async def collect(self, video_id):
        data = await self.request('videos', {'part': 'snippet,statistics', 'id': video_id})
        if not data.get('items'):
            raise SourceError('Видео удалено, закрыто или не существует.')
        video = data['items'][0]
        self.metadata = {'video_id': video_id, 'title': video['snippet']['title'],
                         'channel': video['snippet']['channelTitle'], 'published': video['snippet']['publishedAt'],
                         'statistics': video.get('statistics', {}), 'fetched_at': time.time()}
        token, seen, tokens = None, set(), set()
        while True:
            params = {'part': 'snippet', 'videoId': video_id, 'maxResults': 100, 'textFormat': 'plainText', 'order': 'time'}
            if token:
                params['pageToken'] = token
            page = await self.request('commentThreads', params)
            for thread in page.get('items', []):
                raw = thread['snippet']['topLevelComment']
                if raw['id'] not in seen:
                    seen.add(raw['id'])
                    self.info['received'] += 1
                    yield [self.item(raw)]
                if self.info['received'] >= self.limit:
                    self.info['limit_reached'] = True
                    return
                if thread['snippet'].get('totalReplyCount', 0):
                    reply_token, reply_tokens = None, set()
                    while True:
                        params = {'part': 'snippet', 'parentId': raw['id'], 'maxResults': 100, 'textFormat': 'plainText'}
                        if reply_token:
                            params['pageToken'] = reply_token
                        replies = await self.request('comments', params)
                        batch = []
                        for reply in replies.get('items', []):
                            if reply['id'] not in seen and self.info['received'] < self.limit:
                                seen.add(reply['id'])
                                self.info['received'] += 1
                                batch.append(self.item(reply, raw['id']))
                        if batch:
                            yield batch
                        if self.info['received'] >= self.limit:
                            self.info['limit_reached'] = True
                            return
                        reply_token = replies.get('nextPageToken')
                        if not reply_token:
                            break
                        if reply_token in reply_tokens:
                            raise SourceError('YouTube повторил токен страницы ответов. Сбор остановлен.')
                        reply_tokens.add(reply_token)
            token = page.get('nextPageToken')
            if not token:
                self.info['complete'] = True
                return
            if token in tokens:
                raise SourceError('YouTube повторил токен страницы. Сбор остановлен.')
            tokens.add(token)
