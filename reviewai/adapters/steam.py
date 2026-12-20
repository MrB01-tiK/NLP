"""Steam user reviews through the official Steamworks Web API (IUserReviewsService/GetAppReviews/v1).

The legacy store.steampowered.com/appreviews endpoint is deprecated and is not used.
The API returns English reviews by default; other languages need the `languages` parameter.
"""
import asyncio
import re
from datetime import datetime, timezone
from urllib.parse import unquote

from .base import Adapter
from .http import fetch_json

API_URL = 'https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/'
ALLOWED_HOSTS = ('api.steampowered.com',)
PAGE_SIZE = 100
PAUSE_SECONDS = 1.0


class SteamAdapter(Adapter):
    key = 'steam'
    name = 'Steam'
    hosts = ('steampowered.com',)
    mode = 'api'
    kind = 'review'
    requires_key = None
    reason = 'Отзывы Steam через официальный Steamworks Web API. Ключ не нужен.'

    def identify(self, parts):
        if parts.hostname != 'store.steampowered.com':
            raise ValueError('Нужна ссылка на страницу игры в store.steampowered.com.')
        match = re.match(r'^/app/(\d{1,10})(?:/|$)', parts.path)
        if not match:
            raise ValueError('Нужна ссылка на страницу игры вида store.steampowered.com/app/<номер>.')
        return match.group(1)

    def canonical(self, identifier):
        return f'https://store.steampowered.com/app/{identifier}/'

    def title_hint(self, parts):
        # Steam's review API does not return the game name; the store URL slug is the only name available here.
        match = re.match(r'^/app/\d+/([^/]+)', parts.path)
        if not match:
            return None
        return ' '.join(unquote(match.group(1)).replace('_', ' ').replace('-', ' ').split())[:120] or None

    async def collect(self, identifier, ctx, settings):
        cursor, seen_cursors, seen_ids = '*', set(), set()
        while True:
            payload = await fetch_json(API_URL, {'appid': identifier, 'filter': 'recent', 'review_type': 'all',
                                                 'purchase_type': 'all', 'num_per_page': PAGE_SIZE, 'cursor': cursor},
                                       allowed_hosts=ALLOWED_HOSTS, client=ctx.client, resolver=ctx.resolver)
            page = payload.get('response') or {}
            reviews = page.get('reviews') or []
            if not reviews:
                ctx.info['complete'] = True
                return
            batch = []
            for review in reviews:
                review_id = str(review.get('recommendationid') or '')
                text = (review.get('review') or '').strip()
                if not review_id or not text or review_id in seen_ids:
                    continue
                if ctx.full:
                    break
                seen_ids.add(review_id)
                batch.append(self.row(review_id, text, review))
                ctx.info['received'] += 1
            if batch:
                yield batch
            if ctx.full:
                ctx.mark_limit()
                return
            next_cursor = page.get('cursor')
            if not next_cursor or next_cursor in seen_cursors:
                ctx.info['complete'] = True  # no further cursor means the end of the list
                return
            seen_cursors.add(next_cursor)
            cursor = next_cursor
            await asyncio.sleep(PAUSE_SECONDS)

    @staticmethod
    def row(review_id, text, review):
        created = review.get('timestamp_created')
        return {'external_id': review_id, 'text': text, 'author': '', 'rating': None,
                'likes': int(review.get('votes_up') or 0),
                'published': datetime.fromtimestamp(int(created), timezone.utc).isoformat() if created else None,
                'parent_id': None}
