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
    assert client.get('/api/config').status_code == 200
    assert client.get('/api/objects').json() == []
    assert client.post('/api/login', json={'token': settings.token}).status_code == 404
    assert client.post('/api/jobs', json={'urls': ['https://youtu.be/abcdefghijk']}, headers={'Origin': 'https://other.example'}).status_code == 403
    assert client.get('/api/status', headers={'Authorization': 'Bearer ' + settings.token}).status_code == 200
    assert client.get("/api/objects/' OR 1=1 --").status_code == 404
    assert client.post('/api/jobs', json={'urls': ['http://127.0.0.1']}).status_code == 422
    assert client.post('/api/jobs', json={'urls': ['https://kaspi.kz/shop/p/test-1/']}).status_code == 422
    response = client.get('/')
    assert "script-src 'self'" in response.headers['content-security-policy']
    assert 'RIA_ADMIN_TOKEN' not in response.text
    assert client.cookies.get('ria_visitor')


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
    assert set(stats['sentiments']) == {'positive', 'negative', 'neutral', 'uncertain'}
    assert stats['keywords_sample'] == 3 and stats['keywords']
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
    assert comment == outputs[0]
    assert analyzer.analyze(['12345'])[0]['sentiment'] == 'uncertain'
    assert analyzer.analyze(['12345'])[0]['reason'] == 'language_unknown'
    assert len(analyzer.models) == 1


def test_missing_configuration_fails_closed(tmp_path):
    from reviewai.app import create_app
    settings = Settings(data_dir=tmp_path, model_dir=tmp_path / 'models', token='')
    with TestClient(create_app(settings, start_worker=False)) as client:
        assert client.get('/api/status').status_code == 401
        assert client.get('/api/config').json()['model_ready'] is False
        assert client.post('/api/jobs', json={'urls': ['https://youtu.be/abcdefghijk']}).status_code == 503
        assert client.get('/healthz').status_code == 200


def test_monitor_controls(api_client):
    client, app, settings = api_client
    headers = {'Authorization': 'Bearer ' + settings.token}
    insert_object(app.state.db, 'monitor-fixture', 'youtube')
    client.get('/api/config')
    import hashlib
    owner = hashlib.sha256(client.cookies.get('ria_visitor').encode()).hexdigest()
    app.state.db.execute('UPDATE objects SET owner_id=?', (owner,))
    response = client.put('/api/monitors/monitor-fixture', headers=headers, json={'interval_seconds': 900, 'enabled': True})
    assert response.status_code == 200
    assert client.get('/api/monitors', headers=headers).json()[0]['enabled'] == 1
    assert client.put('/api/monitors/monitor-fixture', headers=headers, json={'interval_seconds': 5}).status_code == 422
    client.put('/api/monitors/monitor-fixture', headers=headers, json={'interval_seconds': 3600, 'enabled': False})
    assert client.get('/api/monitors', headers=headers).json()[0]['enabled'] == 0
    client.delete('/api/monitors/monitor-fixture', headers=headers)
    assert client.get('/api/monitors', headers=headers).json() == []


def test_anonymous_visitors_are_isolated(api_client):
    first, app, settings = api_client
    first.get('/api/config')
    response = first.post('/api/import', data={'text': 'Protocol fixture', 'title': '<script>alert(1)</script>'})
    assert response.status_code == 202
    obj, job = response.json()['object_id'], response.json()['id']
    original_cookie = first.cookies.get('ria_visitor')
    first.cookies.clear()
    assert first.get('/api/objects').json() == []
    assert first.get('/api/jobs').json() == []
    assert first.get('/api/monitors').json() == []
    for suffix in ['', '/reviews']:
        assert first.get('/api/objects/' + obj + suffix).status_code == 404
    assert first.post('/api/jobs/' + job + '/cancel').status_code == 404
    assert first.put('/api/monitors/' + obj, json={'enabled': True}).status_code == 404
    assert first.delete('/api/monitors/' + obj).status_code == 404
    assert first.delete('/api/objects/' + obj).status_code == 404
    first.cookies.clear()
    first.cookies.set('ria_visitor', original_cookie)
    assert first.get('/api/objects/' + obj).status_code == 200
    assert 'owner_id' not in first.get('/api/objects/' + obj).json()


def test_legacy_migration_preserves_data_and_foreign_keys(tmp_path):
    import sqlite3
    path = tmp_path / 'legacy.sqlite3'
    with sqlite3.connect(path) as c:
        c.executescript("""CREATE TABLE objects(id TEXT PRIMARY KEY,source TEXT NOT NULL,url TEXT UNIQUE,
            title TEXT NOT NULL,kind TEXT NOT NULL,metadata TEXT NOT NULL DEFAULT '{}',created REAL NOT NULL,updated REAL NOT NULL);
            INSERT INTO objects VALUES('old','youtube','https://example.test','title','comment','{}',0,0);
            CREATE TABLE reviews(id INTEGER PRIMARY KEY,object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
            external_id TEXT NOT NULL,text TEXT NOT NULL,text_hash TEXT NOT NULL,author TEXT,rating REAL,likes INTEGER DEFAULT 0,
            published TEXT,parent_id TEXT,analysis TEXT,model_version TEXT,seen_job TEXT,fetched REAL NOT NULL, UNIQUE(object_id,external_id));
            INSERT INTO reviews(id,object_id,external_id,text,text_hash,fetched) VALUES(1,'old','x','preserved','h',0);""")
    db = Database(path)
    db.initialize()
    db.initialize()
    assert db.one('SELECT text FROM reviews')['text'] == 'preserved'
    assert db.one('SELECT owner_id FROM objects')['owner_id'] == ''
    db.execute("INSERT INTO objects(id,source,url,title,kind,created,updated,owner_id) VALUES('new','youtube','https://example.test','second','comment',0,0,'visitor')")
    assert db.all('PRAGMA foreign_key_check') == []
    db.execute("DELETE FROM objects WHERE id='old'")
    assert db.all('SELECT * FROM reviews') == []


def test_source_link_public_without_youtube_key(api_client):
    client, app, settings = api_client
    response = client.post('/api/jobs', json={'urls': ['https://youtu.be/abcdefghijk']})
    assert response.status_code == 422
    assert 'key=' not in response.text
    assert client.get('/api/objects').json() == []


def test_aggregate_old_labels_and_empty_text(db):
    from reviewai.analytics import summarize
    insert_object(db)
    for i, label in enumerate(['very_positive', 'mixed', 'very_negative']):
        db.execute('INSERT INTO reviews(object_id,external_id,text,text_hash,analysis,fetched) VALUES(?,?,?,?,?,?)',
                   ('object',str(i),'😀','h',dumps({'sentiment': label, 'language':'unknown', 'confidence':.8, 'aspects':[]}),time.time()))
    result = summarize(db, 'object')
    assert result['sentiments'] == {'positive':1, 'negative':1, 'neutral':0, 'uncertain':1}
    assert result['keywords'] == {}

def test_preparation_uses_validation_and_resumes(tmp_path, monkeypatch):
    from reviewai import prepare
    settings = Settings(data_dir=tmp_path / 'data', model_dir=tmp_path / 'models')
    calls = []
    # Protocol numbers only: test selection logic, never publish these as NLP metrics.
    def simulated_stage(name, config):
        calls.append(name)
        folder = config.model_dir / name
        folder.mkdir(exist_ok=True)
        artifact = folder / 'protocol.txt'
        artifact.write_text('protocol', encoding='utf-8')
        import hashlib
        prepare.save_json(folder / 'manifest.json', {'artifacts': {'protocol.txt': hashlib.sha256(artifact.read_bytes()).hexdigest()}})
        return {'id':name, 'name':name, 'folder':name, 'status':'ready', 'dataset_hash':'protocol',
                'validation':{'macro_f1':{'svm':.9,'distilbert':.5,'xlm-roberta':.4}[name]},
                'test':{'macro_f1':{'svm':.3,'distilbert':.8,'xlm-roberta':.7}[name]}}
    monkeypatch.setattr(prepare, 'supervise', simulated_stage)
    prepare.prepare_all(settings, False)
    assert calls == ['svm','distilbert','xlm-roberta']
    assert (settings.model_dir / 'active.txt').read_text() == 'svm'
    prepare.prepare_all(settings, False)
    assert len(calls) == 3
    (settings.model_dir / 'svm' / 'protocol.txt').write_text('corrupt')
    prepare.prepare_all(settings, False)
    assert calls[-1] == 'svm' and len(calls) == 4


def test_preparation_failure_is_not_retried_forever(tmp_path, monkeypatch):
    from reviewai import prepare
    settings = Settings(data_dir=tmp_path / 'data', model_dir=tmp_path / 'models')
    calls = []
    def unavailable(name, config):
        calls.append(name)
        raise RuntimeError('Protocol resource limit')
    monkeypatch.setattr(prepare, 'supervise', unavailable)
    prepare.prepare_all(settings, False)
    prepare.prepare_all(settings, False)
    assert len(calls) == 3
    prepare.prepare_all(settings, True)
    assert len(calls) == 6
    assert not (settings.model_dir / 'active.txt').exists()


def test_svm_preparation_round_trip_on_small_real_corpus(tmp_path, monkeypatch):
    from collections import Counter
    from reviewai import prepare
    from reviewai.nlp import Analyzer
    if not (ROOT / 'data/training/go_test.tsv').exists():
        pytest.skip('Real corpora not downloaded')
    original = prepare.corpus(ROOT / 'data/training')
    tiny = {}
    for split, rows in original.items():
        counts, chosen = Counter(), []
        for row in rows:
            key = (row['language'], row['label'])
            if counts[key] < (12 if split == 'train' else 4):
                chosen.append(row)
                counts[key] += 1
        tiny[split] = chosen
    monkeypatch.setattr(prepare, 'corpus', lambda directory: tiny)
    settings = Settings(data_dir=tmp_path / 'data', model_dir=tmp_path / 'models')
    # Small integration fit in a temporary directory, not a benchmark or phone training run.
    prepare.stage('svm', settings)
    record = json.loads((settings.model_dir / 'svm-result.json').read_text(encoding='utf-8'))
    assert record['training'] == 'trained'
    assert set(record['test']['per_language']) == {'ru', 'kk', 'en'}
    assert record['test']['n'] == len(tiny['test'])
    assert prepare.artifact_ready(settings, record)
    (settings.model_dir / 'active.txt').write_text(record['folder'], encoding='utf-8')
    analyzer = Analyzer(settings.model_dir)
    assert len(analyzer.analyze([tiny['test'][0]['text']])) == 1
    assert not (settings.model_dir / '.preparing-svm').exists()

@pytest.mark.parametrize('architecture', ['distilbert', 'xlm-roberta'])
def test_transformer_local_round_trip_protocol(tmp_path, architecture):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from reviewai.nlp import TransformerPredictor
    # Tiny random weights only test serialization/inference plumbing. Never production or quality metrics.
    tokenizer = Tokenizer(WordLevel({'[PAD]':0, '[UNK]':1, 'protocol':2, 'text':3}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='[PAD]', unk_token='[UNK]')
    labels = {0:'negative', 1:'neutral', 2:'positive'}
    common = dict(vocab_size=4, num_labels=3, id2label=labels, label2id={v:k for k,v in labels.items()}, pad_token_id=0)
    if architecture == 'distilbert':
        config = transformers.DistilBertConfig(**common, n_layers=1, n_heads=2, dim=16, hidden_dim=32)
    else:
        config = transformers.XLMRobertaConfig(**common, num_hidden_layers=1, num_attention_heads=2, hidden_size=16, intermediate_size=32)
    model = transformers.AutoModelForSequenceClassification.from_config(config)
    model.save_pretrained(tmp_path, safe_serialization=True)
    fast.save_pretrained(tmp_path)
    loaded = TransformerPredictor(str(tmp_path), threads=1)
    probabilities = loaded.predict_proba(['protocol text'] * 3)
    assert probabilities.shape == (3,3)
    assert probabilities.sum(axis=1).tolist() == pytest.approx([1,1,1])
    assert set(loaded.predict(['protocol text'])) <= set(labels.values())

def test_cancellation_during_summary_is_preserved(db, monkeypatch):
    from types import SimpleNamespace
    from reviewai import worker as worker_module
    from reviewai.analytics import summarize
    insert_object(db)
    db.execute('INSERT INTO reviews(object_id,external_id,text,text_hash,fetched) VALUES(?,?,?,?,?)',
               ('object','id','protocol text','hash',time.time()))
    job_id = db.enqueue('object')
    analyzer = SimpleNamespace(version='protocol', analyze=lambda texts, kind: [
        {'sentiment':'uncertain','language':'unknown','confidence':None,'aspects':[]} for _ in texts])
    def cancel_during_summary(database, object_id):
        database.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (job_id,))
        return summarize(database, object_id)
    monkeypatch.setattr(worker_module, 'summarize', cancel_during_summary)
    asyncio.run(worker_module.Worker(None, db, analyzer).process(db.claim()))
    assert db.one('SELECT status FROM jobs')['status'] == 'cancelled'
    assert db.one('SELECT count(*) n FROM snapshots')['n'] == 0


def test_preparation_memory_limit_terminates_child(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from reviewai import prepare
    settings = Settings(data_dir=tmp_path / 'data', model_dir=tmp_path / 'models')
    class Process:
        pid = 123
        returncode = None
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -15
        def wait(self, timeout=None): return self.returncode
    process = Process()
    monkeypatch.setattr(prepare.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(prepare.psutil, 'virtual_memory', lambda: SimpleNamespace(available=8 * 1024**3))
    monkeypatch.setattr(prepare.psutil, 'Process', lambda pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=5 * 1024**3)))
    monkeypatch.setattr(prepare, 'temperature', lambda: None)
    monkeypatch.setattr(prepare.time, 'sleep', lambda seconds: None)
    with pytest.raises(RuntimeError, match='RAM'):
        prepare.supervise('svm', settings)
    assert process.returncode == -15
