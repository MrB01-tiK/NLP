"""Protocol fixtures stay in temporary databases; end-to-end NLP uses downloaded real data."""
import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from reviewai.config import ROOT, Settings
from reviewai.db import Database, dumps
from reviewai.sources import SourceError, YouTube, identify, parse_import
from reviewai.training import normalized, split_rows


@pytest.fixture
def db(tmp_path):
    value = Database(tmp_path / 'test.sqlite3')
    value.initialize()
    return value


def insert_object(db, object_id='object', source='import'):
    now = time.time()
    db.execute('INSERT INTO objects(id,source,title,kind,created,updated) VALUES(?,?,?,?,?,?)',
               (object_id, source, 'Protocol fixture', 'review', now, now))


@pytest.mark.parametrize('url', [
    'http://127.0.0.1/', 'http://[::1]/', 'http://169.254.169.254/latest', 'http://localhost',
    'file:///etc/passwd', 'https://youtube.com.evil.example/watch?v=abcdefghijk',
    'https://youtube.com@127.0.0.1/watch?v=abcdefghijk', 'https://youtube.com:wrong/watch?v=abcdefghijk',
    'https://youtube.com:8443/watch?v=abcdefghijk', 'https://youtube.com\\@localhost/watch?v=abcdefghijk',
    'https://youtube.com/redirect?q=http://localhost', 'https://[broken',
])
def test_ssrf_urls_rejected(url):
    with pytest.raises(ValueError):
        identify(url)


@pytest.mark.parametrize('url', ['https://youtu.be/abcdefghijk?t=2', 'https://www.youtube.com/watch?v=abcdefghijk&list=abc',
                                'https://m.youtube.com/shorts/abcdefghijk', 'https://youtube.com/live/abcdefghijk'])
def test_youtube_normalization(url):
    assert identify(url)['url'] == 'https://www.youtube.com/watch?v=abcdefghijk'


def test_import_validation_and_dedup():
    # These are parser tokens, not reviews or a quality evaluation dataset.
    rows, info = parse_import(b'text,rating,likes,date\nalpha,5,2,2026-01-01\nALPHA,4,1,2026-01-02\nbeta,1,0,\n', 'file.csv', 10)
    assert len(rows) == 2 and info['duplicates_or_empty'] == 1
    assert rows[0]['rating'] == 5 and rows[0]['published'].startswith('2026-01-01')
    for content in [b'[{"text":"alpha","rating":"NaN"}]', b'[{"text":4}]', b'{"x":1}', b'[{"text":"a","likes":-1}]']:
        with pytest.raises(ValueError):
            parse_import(content, 'data.json', 10)
    with pytest.raises(ValueError):
        parse_import(b'a\nb\nc', 'data.txt', 2)


def test_persistent_queue_and_recovery(db):
    insert_object(db)
    job = db.enqueue('object')
    assert db.enqueue('object') == job
    assert db.claim()['id'] == job
    assert db.claim() is None
    db.execute('UPDATE jobs SET lease=? WHERE id=?', (time.time() - 1, job))
    restarted = Database(db.path)
    claimed = restarted.claim()
    assert claimed['id'] == job and claimed['attempts'] == 2


def test_queue_limit_and_monitor_coalescing(db):
    insert_object(db, 'first')
    insert_object(db, 'second')
    db.enqueue('first', 1)
    with pytest.raises(ValueError):
        db.enqueue('second', 1)
    db.execute('INSERT INTO monitors VALUES(?,?,?,?)', ('first', 900, 1, time.time() - 86400))
    db.schedule(50)
    assert db.one('SELECT count(*) n FROM jobs')['n'] == 1
    assert db.one('SELECT next_run FROM monitors')['next_run'] > time.time()


def test_quota_atomic_budget(db):
    assert db.reserve_quota('2026-01-01', 1)
    assert not db.reserve_quota('2026-01-01', 1)
    assert db.reserve_quota('2026-01-02', 1)


def test_changed_source_text_invalidates_cached_analysis(db):
    from reviewai.worker import Worker
    insert_object(db)
    worker = Worker(None, db, None)
    job = {'id': 'protocol-job', 'object_id': 'object'}
    worker.save_reviews(job, [{'external_id': 'id', 'text': 'Transport fixture'}])
    db.execute("UPDATE reviews SET analysis='{}',model_version='test'")
    worker.save_reviews(job, [{'external_id': 'id', 'text': 'Transport fixture', 'likes': 2}])
    assert db.one('SELECT analysis FROM reviews')['analysis'] == '{}'
    worker.save_reviews(job, [{'external_id': 'id', 'text': 'TRANSPORT fixture'}])
    assert db.one('SELECT analysis FROM reviews')['analysis'] is None
    assert db.one('SELECT count(*) n FROM reviews')['n'] == 1


def test_retention_removes_derived_data(db):
    insert_object(db, 'yt', 'youtube')
    insert_object(db, 'local')
    old = time.time() - 30 * 86400
    for object_id in ['yt', 'local']:
        db.execute('INSERT INTO reviews(object_id,external_id,text,text_hash,fetched) VALUES(?,?,?,?,?)', (object_id, 'id', 'protocol', 'hash', old))
        db.execute('INSERT INTO snapshots(object_id,created,statistics) VALUES(?,?,?)', (object_id, time.time(), '{}'))
    db.expire_youtube()
    assert db.one("SELECT count(*) n FROM reviews WHERE object_id='yt'")['n'] == 0
    assert db.one("SELECT count(*) n FROM snapshots WHERE object_id='yt'")['n'] == 0
    assert db.one("SELECT count(*) n FROM reviews WHERE object_id='local'")['n'] == 1


def test_youtube_paginates_threads_and_all_replies(db):
    calls = []
    def item(id):
        return {'id': id, 'snippet': {'textDisplay': 'protocol fixture', 'likeCount': 0}}
    def handler(request):
        calls.append((request.url.path, dict(request.url.params)))
        endpoint = request.url.path.rsplit('/', 1)[-1]
        token = request.url.params.get('pageToken')
        if endpoint == 'videos':
            payload = {'items': [{'snippet': {'title': 'Protocol fixture', 'channelTitle': 'Fixture', 'publishedAt': '2026-01-01'}, 'statistics': {}}]}
        elif endpoint == 'commentThreads':
            payload = {'items': [{'snippet': {'topLevelComment': item('top2' if token else 'top1'), 'totalReplyCount': 0 if token else 2}}]}
            if not token:
                payload['nextPageToken'] = 'next-thread'
        else:
            payload = {'items': [item('reply2' if token else 'reply1')]}
            if not token:
                payload['nextPageToken'] = 'next-reply'
        return httpx.Response(200, json=payload)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            source = YouTube('test-key', db, 100, 100, client)
            rows = [r async for batch in source.collect('abcdefghijk') for r in batch]
            assert {r['external_id'] for r in rows} == {'top1', 'top2', 'reply1', 'reply2'}
            assert source.info['complete'] and source.info['received'] == 4
            assert [r['parent_id'] for r in rows if r['external_id'].startswith('reply')] == ['top1', 'top1']
    asyncio.run(run())
    assert len(calls) == 5


def test_youtube_does_not_echo_key_or_follow_redirect(db):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(302, headers={'Location': 'http://127.0.0.1'}))) as client:
            source = YouTube('secret-value', db, 100, 100, client)
            with pytest.raises(SourceError) as exc:
                await source.request('videos', {'id': 'abcdefghijk'})
            assert 'secret-value' not in str(exc.value)
            assert 'перенаправление' in str(exc.value)
    asyncio.run(run())


def test_network_failure_retries_and_preserves_reason(db, monkeypatch):
    calls = []
    def offline(request):
        calls.append(request)
        raise httpx.ConnectError('offline', request=request)
    async def no_wait(_):
        pass
    monkeypatch.setattr('reviewai.sources.asyncio.sleep', no_wait)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(offline)) as client:
            with pytest.raises(SourceError) as error:
                await YouTube('key', db, 100, 100, client).request('videos', {'id': 'abcdefghijk'})
            assert error.value.retryable
            assert len(calls) == 3
    asyncio.run(run())


def test_real_dataset_split_disjoint():
    file = ROOT / 'data/training/reviews.jsonl'
    if not file.exists():
        pytest.skip('Download real corpora to verify their splits')
    with file.open(encoding='utf-8') as f:
        splits = split_rows([json.loads(line) for line in f])
    keys = {s: {normalized(r['text']) for r in rows} for s, rows in splits.items()}
    assert not keys['train'] & keys['validation']
    assert not keys['train'] & keys['test']
    assert not keys['validation'] & keys['test']
    assert {r['language'] for r in splits['test']} == {'ru', 'kk', 'en'}
    assert {r['label'] for rows in splits.values() for r in rows} == {'positive', 'negative', 'neutral'}


@pytest.fixture
def api_client(tmp_path):
    from reviewai.app import create_app
    if not (ROOT / 'models/active.txt').exists():
        pytest.skip('Train real models first for end-to-end tests')
    settings = Settings(data_dir=tmp_path / 'runtime', model_dir=ROOT / 'models', token='test-only-token-not-a-secret-32-characters', secure_cookie=False)
    app = create_app(settings, start_worker=True)
    with TestClient(app) as client:
        yield client, app, settings


def test_auth_csrf_and_parameterization(api_client):
    client, app, settings = api_client
    assert client.get('/healthz').status_code == 200
    assert client.get('/api/status').status_code == 401
    assert client.post('/api/login', json={'token': 'некорректный ключ'}).status_code == 401
    assert client.post('/api/login', json={'token': settings.token}, headers={'Origin': 'https://other.example'}).status_code == 403
    login = client.post('/api/login', json={'token': settings.token})
    assert login.status_code == 200 and 'HttpOnly' in login.headers['set-cookie']
    assert client.get('/api/status').status_code == 200
    assert client.get("/api/objects/' OR 1=1 --").status_code == 404
    assert client.post('/api/jobs', json={'urls': ['http://127.0.0.1']}).status_code == 422
    assert client.post('/api/jobs', json={'urls': ['https://kaspi.kz/shop/p/test-1/']}).status_code == 422
    assert client.get('/').headers['content-security-policy'].find("script-src 'self'") >= 0
    client.post('/api/logout')
    assert client.get('/api/objects').status_code == 401


def test_real_data_end_to_end(api_client):
    client, app, settings = api_client
    headers = {'Authorization': 'Bearer ' + settings.token}
    rows = []
    with (ROOT / 'data/training/reviews.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if not any(r['language'] == row['language'] for r in rows):
                rows.append(row)
            if len(rows) == 3:
                break
    payload = [{'text': r['text'], 'rating': r['rating'], 'date': '2026-01-01'} for r in rows]
    response = client.post('/api/import', headers=headers, data={'title': 'Real corpus integration test'}, files={'file': ('actual.json', json.dumps(payload).encode(), 'application/json')})
    assert response.status_code == 202, response.text
    object_id = response.json()['object_id']
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        jobs = client.get('/api/jobs', headers=headers).json()
        if jobs[0]['status'] not in ('queued', 'running'):
            break
        time.sleep(.1)
    assert jobs[0]['status'] == 'completed', jobs
    data = client.get('/api/objects/' + object_id, headers=headers).json()
    stats = data['statistics']
    assert stats['total'] == stats['processed'] == 3
    assert sum(stats['sentiments'].values()) == 3
    assert sum(stats['percentages'].values()) == pytest.approx(100, abs=.02)
    assert stats['mean_toxicity'] is None or 0 <= stats['mean_toxicity'] <= 1
    assert client.get('/api/objects/' + object_id + '/reviews?q=%25', headers=headers).json()['total'] == 0
    reviews = client.get('/api/objects/' + object_id + '/reviews', headers=headers).json()
    assert len(reviews['items']) == 3
    assert client.delete('/api/objects/' + object_id, headers=headers).status_code == 200
    assert app.state.db.one('SELECT count(*) n FROM reviews')['n'] == 0
    assert app.state.db.one('SELECT count(*) n FROM snapshots')['n'] == 0


def test_abstention_and_actual_rating_not_an_input(api_client):
    _, app, _ = api_client
    analyzer = app.state.analyzer
    with (ROOT / 'data/training/reviews.jsonl').open(encoding='utf-8') as f:
        text = json.loads(next(f))['text']
    outputs = analyzer.analyze([text, text])
    assert outputs[0] == outputs[1]
    comment = analyzer.analyze([text], kind='comment')[0]
    assert comment['sentiment'] == 'uncertain'
    assert comment['confidence'] is None
    assert comment['toxicity'] is None or 0 <= comment['toxicity'] <= 1


def test_missing_configuration_fails_closed(tmp_path):
    from reviewai.app import create_app
    settings = Settings(data_dir=tmp_path, model_dir=tmp_path / 'models', token='')
    with TestClient(create_app(settings, start_worker=False)) as client:
        assert client.get('/api/status').status_code == 503
        assert client.get('/healthz').status_code == 200


def test_monitor_controls(api_client):
    client, app, settings = api_client
    headers = {'Authorization': 'Bearer ' + settings.token}
    insert_object(app.state.db, 'monitor-fixture', 'youtube')
    response = client.put('/api/monitors/monitor-fixture', headers=headers, json={'interval_seconds': 900, 'enabled': True})
    assert response.status_code == 200
    assert client.get('/api/monitors', headers=headers).json()[0]['enabled'] == 1
    assert client.put('/api/monitors/monitor-fixture', headers=headers, json={'interval_seconds': 5}).status_code == 422
    client.put('/api/monitors/monitor-fixture', headers=headers, json={'interval_seconds': 3600, 'enabled': False})
    assert client.get('/api/monitors', headers=headers).json()[0]['enabled'] == 0
    client.delete('/api/monitors/monitor-fixture', headers=headers)
    assert client.get('/api/monitors', headers=headers).json() == []
