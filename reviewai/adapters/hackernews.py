"""Hacker News comments through the official Firebase API (https://github.com/HackerNews/API)."""
import asyncio
import html
import re
from collections import deque
from datetime import datetime, timezone
from urllib.parse import parse_qs

from .base import Adapter, SourceError
from .http import fetch_json

API_BASE = 'https://hacker-news.firebaseio.com/v0'
ALLOWED_HOSTS = ('hacker-news.firebaseio.com',)
CONCURRENCY = 8
MAX_REQUESTS = 5000


def clean(markup):
    """HN comments are HTML fragments; keep the words, drop the tags."""
    if not markup:
        return ''
    text = re.sub(r'<p>', '\n', markup)
    text = re.sub(r'<[^>]+>', '', text)
    return html.unescape(text).strip()


class HackerNewsAdapter(Adapter):
    key = 'hackernews'
    name = 'Hacker News'
    hosts = ('news.ycombinator.com',)
    mode = 'api'
    kind = 'comment'
    requires_key = None
    reason = 'Комментарии Hacker News через официальный Firebase API. Ключ не нужен.'

    def identify(self, parts):
        if parts.hostname != 'news.ycombinator.com' or parts.path.rstrip('/') != '/item':
            raise ValueError('Нужна ссылка вида news.ycombinator.com/item?id=<номер>.')
        value = parse_qs(parts.query).get('id', [''])[0]
        if not value or not value.isdigit() or len(value) > 12:
            raise ValueError('В ссылке Hacker News не найден номер материала.')
        return value

    def canonical(self, identifier):
        return f'https://news.ycombinator.com/item?id={identifier}'

    async def item(self, item_id, ctx):
        return await fetch_json(f'{API_BASE}/item/{int(item_id)}.json', None, allowed_hosts=ALLOWED_HOSTS,
                                client=ctx.client, resolver=ctx.resolver)

    async def collect(self, identifier, ctx, settings):
        root = await self.item(identifier, ctx)
        if not root:
            raise SourceError('Материал Hacker News не найден или удалён.')
        ctx.metadata = {'title': root.get('title') or f'Hacker News · {identifier}', 'item_id': identifier}
        queue, requests, seen = deque(root.get('kids') or []), 1, set()
        while queue and not ctx.full:
            if requests >= MAX_REQUESTS:
                ctx.info['request_limit_reached'] = True
                break
            ids = [queue.popleft() for _ in range(min(CONCURRENCY, len(queue)))]
            requests += len(ids)
            items = await asyncio.gather(*(self.item(i, ctx) for i in ids))
            rows = []
            for item in items:
                if not item:
                    continue
                queue.extend(item.get('kids') or [])
                if item.get('type') != 'comment' or item.get('deleted') or item.get('dead'):
                    continue
                text = clean(item.get('text'))
                if not text or str(item['id']) in seen or ctx.full:
                    continue
                seen.add(str(item['id']))
                rows.append(self.row(item, text))
                ctx.info['received'] += 1
            if rows:
                yield rows
        if ctx.full:
            ctx.mark_limit()
        elif not ctx.info.get('request_limit_reached'):
            ctx.info['complete'] = True

    @staticmethod
    def row(item, text):
        published = item.get('time')
        return {'external_id': str(item['id']), 'text': text, 'author': '', 'rating': None, 'likes': 0,
                'published': datetime.fromtimestamp(int(published), timezone.utc).isoformat() if published else None,
                'parent_id': str(item['parent']) if item.get('parent') else None}
