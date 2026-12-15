"""Adapter tests on fixtures: no live requests. Covers identification, collection, pagination,
limits, the HTTP guard (SSRF, redirects, 403/429, size, retries) and the registry."""
import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest

from reviewai.adapters import ADAPTERS, BY_KEY, SOURCE_INFO, identify
from reviewai.adapters import http as guard
from reviewai.adapters.base import Collection, SourceError
from reviewai.adapters.hackernews import HackerNewsAdapter
from reviewai.adapters.steam import SteamAdapter

FIXTURES = Path(__file__).parent / 'fixtures'


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


async def public_ok(host):
    return None


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        return None
    monkeypatch.setattr(asyncio, 'sleep', instant)
    monkeypatch.setattr('reviewai.adapters.steam.PAUSE_SECONDS', 0)


async def collect_all(adapter, identifier, ctx):
    rows = []
    async for batch in adapter.collect(identifier, ctx, None):
        rows.extend(batch)
    return rows


# ---- identification and registry -------------------------------------------------------------

def test_registry_keys_unique_and_every_entry_has_hosts():
    assert len({a.key for a in ADAPTERS}) == len(ADAPTERS)
    assert all(a.hosts for a in ADAPTERS)


@pytest.mark.parametrize('url,key,ident', [
    ('https://store.steampowered.com/app/730/CounterStrike_2/', 'steam', '730'),
    ('https://store.steampowered.com/app/570', 'steam', '570'),
    ('https://news.ycombinator.com/item?id=12345', 'hackernews', '12345'),
])
def test_api_sources_identified(url, key, ident):
    detected = identify(url)
    assert detected['source'] == key and detected['mode'] == 'api' and detected['identifier'] == ident


@pytest.mark.parametrize('url', [
    'https://store.steampowered.com/search/?term=x', 'https://store.steampowered.com/app/abc/',
    'https://news.ycombinator.com/newest', 'https://news.ycombinator.com/item?id=abc',
])
def test_api_sources_reject_wrong_shapes(url):
    with pytest.raises(ValueError):
        identify(url)


@pytest.mark.parametrize('url,key', [
    ('https://vk.com/wall-1_2', 'vk'), ('https://maps.google.com/?cid=1', 'google_maps'),
    ('https://apps.apple.com/app/id1', 'app_store'), ('https://www.reddit.com/r/x/comments/1/', 'reddit'),
    ('https://www.ozon.ru/product/x-1/', 'ozon'), ('https://kaspi.kz/shop/p/x/', 'kaspi'),
])
def test_recognised_but_not_collected_offer_file_upload(url, key):
    detected = identify(url)
    assert detected['source'] == key and detected['mode'] == 'import'
    assert detected['identifier'] is None
    assert 'загрузите файл' in detected['reason'].lower() or 'csv' in detected['reason'].lower()


def test_unknown_host_still_rejected():
    with pytest.raises(ValueError, match='не поддерживается'):
        identify('https://example.test/product/1')


def test_source_info_exposed_for_frontend():
    assert SOURCE_INFO['steam']['mode'] == 'api' and SOURCE_INFO['hackernews']['mode'] == 'api'
    assert SOURCE_INFO['vk']['mode'] == 'import'


# ---- Steam: fixtures, pagination, limits -------------------------------------------------------

def steam_transport(pages, seen):
    def handler(request):
        seen.append(dict(request.url.params))
        cursor = request.url.params['cursor']
        return httpx.Response(200, json=pages[cursor])
    return httpx.MockTransport(handler)


def test_steam_paginates_until_empty_page_and_skips_blank_reviews():
    pages = {'*': load('steam_page1.json'), 'cursor-page-2': load('steam_page2.json'),
             'cursor-page-3': {'response': {'reviews': [], 'cursor': 'cursor-page-3'}}}
    seen = []
    ctx = Collection(limit=100, client=httpx.AsyncClient(transport=steam_transport(pages, seen)), resolver=public_ok)
    rows = asyncio.run(collect_all(BY_KEY['steam'], '730', ctx))
    assert [r['external_id'] for r in rows] == ['1001', '1003']
    assert ctx.info['complete'] is True and ctx.info['received'] == 2
    assert [p['cursor'] for p in seen] == ['*', 'cursor-page-2', 'cursor-page-3']
    assert all(p['appid'] == '730' and p['filter'] == 'recent' for p in seen)
    assert rows[0]['published'].startswith('2023-11-14')  # timestamp 1700000000
    assert rows[0]['author'] == ''  # no Steam ids stored


def test_steam_stops_at_limit_and_reports_it():
    pages = {'*': load('steam_page1.json'), 'cursor-page-2': load('steam_page2.json')}
    ctx = Collection(limit=1, client=httpx.AsyncClient(transport=steam_transport(pages, [])), resolver=public_ok)
    rows = asyncio.run(collect_all(BY_KEY['steam'], '730', ctx))
    assert len(rows) == 1 and ctx.info['limit_reached'] is True and ctx.info['complete'] is False


def test_steam_stop_on_429_does_not_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429)
    ctx = Collection(limit=100, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), resolver=public_ok)
    with pytest.raises(SourceError, match='HTTP 429'):
        asyncio.run(collect_all(BY_KEY['steam'], '730', ctx))
    assert len(calls) == 1


# ---- Hacker News: fixtures, tree walk, deleted items, limits ----------------------------------

def hn_transport(items, seen):
    def handler(request):
        seen.append(request.url.path)
        item_id = request.url.path.rsplit('/', 1)[-1].removesuffix('.json')
        # Firebase answers a missing item with the literal body `null`, not an empty body.
        return httpx.Response(200, content=json.dumps(items.get(item_id)).encode('utf-8'))
    return httpx.MockTransport(handler)


def test_hackernews_walks_comment_tree_and_cleans_html():
    seen = []
    ctx = Collection(limit=100, client=httpx.AsyncClient(transport=hn_transport(load('hn_items.json'), seen)), resolver=public_ok)
    rows = asyncio.run(collect_all(HackerNewsAdapter(), '100', ctx))
    by_id = {r['external_id']: r for r in rows}
    assert set(by_id) == {'101', '103', '104'}           # deleted 102 is skipped, its child is kept
    assert by_id['101']['text'] == 'Первый & отзыв ссылка'
    assert by_id['103']['parent_id'] == '101'
    assert ctx.info['complete'] is True
    assert ctx.metadata['title'] == 'Fixture story'


def test_hackernews_limit_stops_walk():
    ctx = Collection(limit=1, client=httpx.AsyncClient(transport=hn_transport(load('hn_items.json'), [])), resolver=public_ok)
    rows = asyncio.run(collect_all(HackerNewsAdapter(), '100', ctx))
    assert len(rows) == 1 and ctx.info['limit_reached'] is True


def test_hackernews_missing_story_is_a_clear_error():
    ctx = Collection(limit=10, client=httpx.AsyncClient(transport=hn_transport({}, [])), resolver=public_ok)
    with pytest.raises(SourceError, match='не найден'):
        asyncio.run(collect_all(HackerNewsAdapter(), '999', ctx))


# ---- HTTP guard: SSRF, redirects, status codes, size, host allow-list ---------------------------

def test_dns_to_private_address_is_blocked(monkeypatch):
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: [(2, 1, 6, '', ('127.0.0.1', 443))])
    with pytest.raises(SourceError, match='непубличный'):
        asyncio.run(guard.public_addresses('api.steampowered.com'))


def test_dns_to_metadata_address_is_blocked(monkeypatch):
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: [(2, 1, 6, '', ('169.254.169.254', 443))])
    with pytest.raises(SourceError):
        asyncio.run(guard.public_addresses('hacker-news.firebaseio.com'))


def test_private_dns_means_no_request_is_sent():
    sent = []
    async def private(host):
        raise SourceError('DNS указывает на непубличный адрес; запрос заблокирован.')
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200, json={})))
    with pytest.raises(SourceError):
        asyncio.run(guard.fetch_json('https://api.steampowered.com/x', None, allowed_hosts=('api.steampowered.com',),
                                     client=client, resolver=private))
    assert sent == []


def test_redirect_is_refused():
    calls = []
    def handler(request):
        calls.append(1)
        return httpx.Response(302, headers={'location': 'http://127.0.0.1/admin'})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SourceError, match='перенаправление'):
        asyncio.run(guard.fetch_json('https://api.steampowered.com/x', None, allowed_hosts=('api.steampowered.com',),
                                     client=client, resolver=public_ok))
    assert len(calls) == 1


def test_403_stops_immediately_with_honest_message():
    calls = []
    def handler(request):
        calls.append(1)
        return httpx.Response(403)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SourceError, match='HTTP 403'):
        asyncio.run(guard.fetch_json('https://api.steampowered.com/x', None, allowed_hosts=('api.steampowered.com',),
                                     client=client, resolver=public_ok))
    assert len(calls) == 1


def test_server_errors_are_retried_then_reported():
    calls = []
    def handler(request):
        calls.append(1)
        return httpx.Response(503)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SourceError) as info:
        asyncio.run(guard.fetch_json('https://api.steampowered.com/x', None, allowed_hosts=('api.steampowered.com',),
                                     client=client, resolver=public_ok, retries=2))
    assert len(calls) == 3 and info.value.retryable is True


def test_oversized_response_is_refused(monkeypatch):
    monkeypatch.setattr(guard, 'MAX_BYTES', 50)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b'x' * 500)))
    with pytest.raises(SourceError, match='превысил'):
        asyncio.run(guard.fetch_json('https://api.steampowered.com/x', None, allowed_hosts=('api.steampowered.com',),
                                     client=client, resolver=public_ok))


def test_host_outside_allow_list_is_a_programming_error():
    with pytest.raises(RuntimeError):
        asyncio.run(guard.fetch_json('https://evil.example/x', None, allowed_hosts=('api.steampowered.com',),
                                     client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))),
                                     resolver=public_ok))
