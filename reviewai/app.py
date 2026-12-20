import asyncio
import hashlib
import json
import logging
import secrets
import re
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler

import psutil
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analytics import summarize
from .config import ROOT, Settings
from .db import Database, dumps
from .explain import verdict
from .nlp import Analyzer
from .ratelimit import SlidingWindow
from .adapters import BY_KEY
from .sources import SOURCE_INFO, identify, parse_import, text_hash
from .worker import Worker


class ExplainBody(BaseModel):
    text: str = Field(max_length=1000)


class Links(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=1)


class Monitor(BaseModel):
    interval_seconds: int = 3600
    enabled: bool = True


class BodyLimit:
    """Enforce size even for chunked requests before multipart parsing."""
    def __init__(self, app, limit=12 * 1024 * 1024):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['method'] not in ('POST', 'PUT', 'PATCH'):
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            size += len(message.get('body', b''))
            if size > self.limit:
                return await JSONResponse({'detail': 'Размер запроса превышает 12 MiB.'}, status_code=413)(scope, receive, send)
            chunks.append(message)
            if not message.get('more_body'):
                break
        iterator = iter(chunks)
        async def replay():
            return next(iterator, {'type': 'http.request', 'body': b'', 'more_body': False})
        await self.app(scope, replay, send)


def create_app(settings=None, start_worker=True):
    settings = settings or Settings()
    db = Database(settings.database)
    db.initialize()
    started = time.time()
    limits = OrderedDict()

    @asynccontextmanager
    async def lifespan(app):
        logger = logging.getLogger('reviewai')
        handler = RotatingFileHandler(settings.data_dir / 'service.log', maxBytes=5 * 1024**2, backupCount=3, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        # HTTP libraries must not log URLs containing API keys or Telegram tokens.
        logging.getLogger('httpx').setLevel(logging.WARNING)
        logging.getLogger('httpcore').setLevel(logging.WARNING)
        try:
            app.state.analyzer = await asyncio.to_thread(Analyzer, settings.model_dir, settings.threads)
        except Exception:
            logger.error('Model load failed; check artifact integrity and installed versions')
            raise
        db.expire_youtube()
        interrupted = db.fail_interrupted()
        if interrupted:
            logger.warning('Marked %s interrupted job(s) as failed after restart', interrupted)
        worker = Worker(settings, db, app.state.analyzer)
        task = asyncio.create_task(worker.run()) if start_worker else None
        app.state.worker = worker
        psutil.cpu_percent()
        try:
            yield
        finally:
            worker.stop.set()
            if task:
                # Let the current bounded network/inference batch finish before process exit.
                await task
            logger.removeHandler(handler)
            handler.close()

    app = FastAPI(title='Review Intelligence AI', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.db, app.state.settings = db, settings
    app.add_middleware(BodyLimit)

    @app.middleware('http')
    async def guard(request, call_next):
        path = request.url.path
        # /api/explain has its own per-owner and per-IP limit; the generic write bucket would cap it at 12 per minute.
        if path.startswith('/api/') and path != '/api/explain':
            peer = request.client.host if request.client else 'unknown'
            writing = request.method not in ('GET', 'HEAD')
            key = (peer, 'write' if writing else 'read')
            now = time.monotonic()
            queue = limits.setdefault(key, deque())
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= (12 if writing else 180):
                return JSONResponse({'detail': 'Слишком много запросов. Повторите через минуту.'}, 429, headers={'Retry-After': '60'})
            queue.append(now)
            limits.move_to_end(key)
            while len(limits) > 4096:
                limits.popitem(last=False)
            origin = request.headers.get('origin')
            if request.method not in ('GET', 'HEAD') and origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
                return JSONResponse({'detail': 'Запрос с другого сайта запрещён.'}, 403)
        visitor = request.cookies.get('ria_visitor', '')
        fresh = not re.fullmatch(r'[A-Za-z0-9_-]{43}', visitor)
        if fresh:
            visitor = secrets.token_urlsafe(32)
        request.state.owner_id = hashlib.sha256(visitor.encode()).hexdigest()
        response = await call_next(request)
        if fresh:
            response.set_cookie('ria_visitor', visitor, httponly=True, secure=settings.secure_cookie,
                                samesite='strict', max_age=30 * 86400, path='/')
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        if path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    def is_admin(request):
        header = request.headers.get('authorization', '')
        return len(settings.token) >= 24 and secrets.compare_digest(
            header.encode(), ('Bearer ' + settings.token).encode())

    def authenticated(request: Request):
        if not is_admin(request):
            raise HTTPException(401, 'Административный доступ закрыт.')

    auth = [Depends(authenticated)]

    def object_or_404(object_id, request):
        obj = db.one('SELECT * FROM objects WHERE id=?', (object_id,))
        if not obj or (obj['owner_id'] != request.state.owner_id and not is_admin(request)):
            raise HTTPException(404, 'Объект не найден.')
        obj.pop('owner_id')
        return obj

    def check_capacity(c, request, new_object=True):
        # Лимиты действуют внутри транзакции: параллельные запросы не обходят очередь.
        owner = request.state.owner_id
        if new_object and c.execute('SELECT count(*) FROM objects WHERE owner_id=?', (owner,)).fetchone()[0] >= 20:
            raise HTTPException(429, 'Сохранено 20 ссылок. Удалите ненужные результаты.')
        if c.execute("SELECT count(*) FROM jobs j JOIN objects o ON o.id=j.object_id WHERE o.owner_id=? AND j.status IN ('queued','running')", (owner,)).fetchone()[0] >= 2:
            raise HTTPException(429, 'Дождитесь завершения текущих задач.')
        if new_object and c.execute('SELECT count(*) FROM objects').fetchone()[0] >= 1000:
            raise HTTPException(429, 'Хранилище заполнено. Обратитесь к владельцу сервера.')

    @app.get('/healthz')
    def health():
        return {'status': 'ok', 'model_ready': bool(app.state.analyzer.models)}

    @app.get('/api/config')
    def configuration():
        return {'sources': SOURCE_INFO, 'youtube_configured': bool(settings.youtube_key), 'max_texts': settings.max_texts,
                'max_queue': settings.max_queue, 'monitor_intervals': [900, 1800, 3600, 21600, 43200, 86400],
                'model_ready': bool(app.state.analyzer.models), 'model_error': app.state.analyzer.error}

    @app.get('/api/detect')
    def detect(url: str):
        try:
            return identify(url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post('/api/jobs', status_code=202)
    def submit(body: Links, request: Request):
        if not app.state.analyzer.models:
            raise HTTPException(503, app.state.analyzer.error)
        try:
            detected = [identify(url.strip()) for url in body.urls]
            for source in detected:
                if source['mode'] != 'api':
                    raise ValueError(source['reason'])
            for source in detected:
                adapter = BY_KEY[source['source']]
                if adapter.requires_key and not getattr(settings, adapter.requires_key):
                    raise ValueError(f'Сбор {adapter.name} пока не настроен владельцем сервера. Можно загрузить файл отзывов.')
            jobs, now = [], time.time()
            with db.connect() as c:
                c.execute('BEGIN IMMEDIATE')
                for source in detected:
                    row = c.execute('SELECT id FROM objects WHERE url=? AND owner_id=?', (source['url'], request.state.owner_id)).fetchone()
                    check_capacity(c, request, new_object=not row)
                    object_id = row[0] if row else uuid.uuid4().hex
                    if not row:
                        c.execute('INSERT INTO objects(id,source,url,title,kind,created,updated,owner_id) VALUES(?,?,?,?,?,?,?,?)',
                                  (object_id, source['source'], source['url'], f"{source['name']} · {source['title_hint'] or source['identifier']}", source['kind'], now, now, request.state.owner_id))
                    jobs.append({'id': db.enqueue(object_id, settings.max_queue, c), 'object_id': object_id})
            return {'jobs': jobs}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post('/api/import', status_code=202)
    async def import_reviews(request: Request, title: str = Form('Импорт отзывов', max_length=200), kind: str = Form('review'),
                             text: str = Form(''), file: UploadFile | None = File(None)):
        if not app.state.analyzer.models:
            raise HTTPException(503, app.state.analyzer.error)
        if kind not in ('review', 'comment'):
            raise HTTPException(422, 'Тип данных: review или comment.')
        if file and text.strip():
            raise HTTPException(422, 'Выберите файл или ручной ввод.')
        data = await file.read(10 * 1024 * 1024 + 1) if file else text.encode('utf-8')
        if len(data) > 10 * 1024 * 1024:
            raise HTTPException(413, 'Максимальный размер файла: 10 MiB.')
        try:
            rows, info = parse_import(data, file.filename or 'upload.txt' if file else 'manual.txt', settings.max_texts)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        object_id, now = uuid.uuid4().hex, time.time()
        try:
            with db.connect() as c:
                c.execute('BEGIN IMMEDIATE')
                check_capacity(c, request)
                c.execute('INSERT INTO objects(id,source,title,kind,created,updated,owner_id) VALUES(?,?,?,?,?,?,?)', (object_id, 'import', title.strip() or 'Импорт', kind, now, now, request.state.owner_id))
                job_id = db.enqueue(object_id, settings.max_queue, c)
                c.execute('UPDATE jobs SET collection=? WHERE id=?', (dumps(info), job_id))
                c.executemany('INSERT INTO reviews(object_id,external_id,text,text_hash,author,rating,likes,published,fetched) VALUES(?,?,?,?,?,?,?,?,?)',
                              [(object_id, r['external_id'], r['text'], text_hash(r['text']), r['author'], r['rating'], r['likes'], r['published'], now) for r in rows])
        except ValueError as exc:
            raise HTTPException(429, str(exc)) from None
        return {'object_id': object_id, 'id': job_id, 'collection': info}

    @app.get('/api/jobs')
    def jobs(request: Request):
        return db.all('SELECT j.*,o.title FROM jobs j JOIN objects o ON o.id=j.object_id WHERE o.owner_id=? ORDER BY j.created DESC LIMIT 100', (request.state.owner_id,))

    @app.post('/api/jobs/{job_id}/cancel')
    def cancel(job_id: str, request: Request):
        job = db.one('SELECT object_id FROM jobs WHERE id=?', (job_id,))
        object_or_404(job['object_id'] if job else '', request)
        if not db.execute("UPDATE jobs SET status='cancelled',stage='Отменено',finished=?,lease=NULL WHERE id=? AND status IN ('queued','running')", (time.time(), job_id)):
            raise HTTPException(409, 'Задача уже завершена или отсутствует.')
        return {'ok': True}

    @app.post('/api/objects/{object_id}/analyze', status_code=202)
    def reanalyze(object_id: str, request: Request):
        object_or_404(object_id, request)
        try:
            with db.connect() as c:
                c.execute('BEGIN IMMEDIATE')
                check_capacity(c, request, new_object=False)
                return {'id': db.enqueue(object_id, settings.max_queue, c), 'object_id': object_id}
        except ValueError as exc:
            raise HTTPException(429, str(exc)) from None

    @app.get('/api/objects')
    def objects(request: Request):
        return db.all('''SELECT o.id,o.title,o.source,o.url,o.updated, (SELECT count(*) FROM reviews r WHERE r.object_id=o.id) AS texts,
            (SELECT status FROM jobs j WHERE j.object_id=o.id ORDER BY created DESC LIMIT 1) AS status
            FROM objects o WHERE o.owner_id=? ORDER BY updated DESC LIMIT 200''', (request.state.owner_id,))

    explain_limit = SlidingWindow(limit=20, window_seconds=60)
    terms_cache = OrderedDict()

    def terms_for(object_id, obj):
        """Top positive and negative word n-grams of an object; cached per object version and model."""
        analyzer = app.state.analyzer
        if analyzer.explainer is None:
            return None
        key = (object_id, obj['updated'], analyzer.version)
        if key not in terms_cache:
            texts = [r['text'] for r in db.all('SELECT text FROM reviews WHERE object_id=? AND text<>\'\'', (object_id,))]
            terms_cache[key] = analyzer.explainer.term_scores(texts) if texts else {'positive': [], 'negative': []}
            while len(terms_cache) > 64:
                terms_cache.popitem(last=False)
        return terms_cache[key]

    @app.post('/api/explain')
    def explain_text(body: ExplainBody, request: Request):
        text = body.text
        if not text.strip():
            raise HTTPException(422, 'Введите текст для проверки.')
        if not app.state.analyzer.models:
            raise HTTPException(503, app.state.analyzer.error)
        client = request.client.host if request.client else 'unknown'
        if not explain_limit.allow(('owner', request.state.owner_id)) or not explain_limit.allow(('ip', client)):
            raise HTTPException(429, 'Слишком много запросов. Подождите минуту.')
        analyzer = app.state.analyzer
        if analyzer.explainer is None:
            raise HTTPException(501, 'Объяснение недоступно для текущей модели.')
        result = analyzer.analyze([text], 'review')[0]
        probs = analyzer.probabilities('sentiment', [text])[0]
        predicted = max(probs, key=probs.get)
        return {'sentiment': result['sentiment'], 'confidence': result['confidence'], 'reason': result['reason'],
                'probabilities': probs, 'model_version': analyzer.version,
                **analyzer.explainer.explain(text, predicted)}

    @app.get('/api/objects/{object_id}/terms')
    def object_terms(object_id: str, request: Request):
        obj = object_or_404(object_id, request)
        if app.state.analyzer.explainer is None:
            raise HTTPException(501, 'Объяснение недоступно для текущей модели.')
        return terms_for(object_id, obj)

    @app.get('/api/objects/{object_id}')
    def detail(object_id: str, request: Request):
        obj = object_or_404(object_id, request)
        obj['metadata'] = json.loads(obj['metadata'])
        obj['statistics'] = summarize(db, object_id)
        obj['verdict'] = verdict(obj['statistics'], terms_for(object_id, obj))
        return obj

    @app.get('/api/objects/{object_id}/reviews')
    def reviews(object_id: str, request: Request, q: str = '', sentiment: str = '', language: str = '',
                offset: int = 0, limit: int = 50, explain: int = 0):
        object_or_404(object_id, request)
        if offset < 0 or not 1 <= limit <= 100 or len(q) > 200:
            raise HTTPException(422, 'Некорректные параметры страницы.')
        clauses, params = ['object_id=?'], [object_id]
        for field, value in [('sentiment', sentiment), ('language', language)]:
            if value:
                clauses.append(f"json_extract(analysis,'$.{field}')=?")
                params.append(value)
        if q:
            clauses.append("text LIKE ? ESCAPE '\\'")
            params.append('%' + q.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%')
        where = ' AND '.join(clauses)
        count = db.one('SELECT count(*) n FROM reviews WHERE ' + where, params)['n']
        rows = db.all('SELECT * FROM reviews WHERE ' + where + ' ORDER BY id LIMIT ? OFFSET ?', params + [limit, offset])
        for row in rows:
            row['analysis'] = json.loads(row['analysis']) if row['analysis'] else None
        if explain and app.state.analyzer.explainer and rows:
            if limit > 100:
                raise HTTPException(422, 'Некорректные параметры страницы.')
            texts = [row['text'] for row in rows]
            current = app.state.analyzer.version
            for row, probs in zip(rows, app.state.analyzer.probabilities('sentiment', texts)):
                predicted = max(probs, key=probs.get)
                row['explanation'] = {**app.state.analyzer.explainer.explain(row['text'], predicted),
                                      'current_model': row['model_version'] == current}
        return {'total': count, 'items': rows, 'offset': offset, 'limit': limit}

    @app.delete('/api/objects/{object_id}')
    def delete(object_id: str, request: Request):
        object_or_404(object_id, request)
        if db.one("SELECT id FROM jobs WHERE object_id=? AND status='running'", (object_id,)):
            raise HTTPException(409, 'Дождитесь завершения активной задачи перед удалением.')
        db.execute('DELETE FROM objects WHERE id=?', (object_id,))
        app.state.analyzer.cache.clear()
        return {'ok': True}

    @app.get('/api/monitors')
    def monitors(request: Request):
        return db.all('SELECT m.*,o.title,o.url FROM monitors m JOIN objects o ON o.id=m.object_id WHERE o.owner_id=? ORDER BY next_run', (request.state.owner_id,))

    @app.put('/api/monitors/{object_id}')
    def set_monitor(object_id: str, body: Monitor, request: Request):
        obj = object_or_404(object_id, request)
        if obj['source'] != 'youtube':
            raise HTTPException(422, 'Мониторинг доступен для подключённого YouTube API.')
        if body.interval_seconds not in (900, 1800, 3600, 21600, 43200, 86400):
            raise HTTPException(422, 'Недопустимый интервал.')
        with db.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            existing = c.execute('SELECT enabled FROM monitors WHERE object_id=?', (object_id,)).fetchone()
            if body.enabled and (not existing or not existing['enabled']):
                if c.execute('SELECT count(*) FROM monitors WHERE enabled=1').fetchone()[0] >= 30:
                    raise HTTPException(429, 'Лимит мониторинга сервера достигнут.')
                count = c.execute('SELECT count(*) FROM monitors m JOIN objects o ON o.id=m.object_id WHERE o.owner_id=? AND m.enabled=1', (request.state.owner_id,)).fetchone()[0]
                if count >= 3:
                    raise HTTPException(429, 'Можно отслеживать до трёх ссылок одновременно.')
            c.execute('INSERT INTO monitors VALUES(?,?,?,?) ON CONFLICT(object_id) DO UPDATE SET interval_seconds=excluded.interval_seconds,enabled=excluded.enabled,next_run=excluded.next_run',
                      (object_id, body.interval_seconds, int(body.enabled), time.time() + body.interval_seconds))
        return {'ok': True}

    @app.delete('/api/monitors/{object_id}')
    def delete_monitor(object_id: str, request: Request):
        object_or_404(object_id, request)
        db.execute('DELETE FROM monitors WHERE object_id=?', (object_id,))
        return {'ok': True}

    @app.get('/api/models')
    def models():
        exam_path = ROOT / 'results/exam/public_comparison.json'
        if exam_path.exists():
            report = json.loads(exam_path.read_text(encoding='utf-8'))
            if app.state.analyzer.manifest.get('version') == 'exam-transformer':
                report['selected'] = 'transformer'
                report['note'] = 'Сайт демонстрирует дообученный экзаменационный DistilBERT. Метрики ниже — общий русский test из 450 отзывов; YouTube и другие языки отдельно не проверены.'
            return report
        path = settings.model_dir / 'comparison.json'
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
            'models': [], 'selected': None,
            'note': 'Сравнение SVM, DistilBERT и XLM-RoBERTa ещё не выполнено. Используется сохранённая базовая модель.'}

    @app.get('/api/status', dependencies=auth)
    def status():
        memory, swap, disk = psutil.virtual_memory(), psutil.swap_memory(), psutil.disk_usage(str(settings.data_dir))
        heartbeat = db.one("SELECT value FROM runtime WHERE name='heartbeat'")
        recent = [json.loads(r['collection']) for r in db.all("SELECT collection FROM jobs WHERE status IN ('completed','partial') ORDER BY finished DESC LIMIT 20")]
        timed = [r for r in recent if r.get('analysis_seconds') and 'processed_texts' in r]
        throughput = sum(r['processed_texts'] for r in timed) / sum(r['analysis_seconds'] for r in timed) if timed else None
        return {'online': True, 'uptime_seconds': time.time() - started, 'host_uptime_seconds': time.time() - psutil.boot_time(),
                'cpu_percent': psutil.cpu_percent(), 'cpu_count': psutil.cpu_count(),
                'ram_used': memory.used, 'ram_total': memory.total, 'process_ram': psutil.Process().memory_info().rss,
                'swap_used': swap.used, 'swap_total': swap.total, 'disk_free': disk.free, 'disk_total': disk.total,
                'jobs': {r['status']: r['n'] for r in db.all('SELECT status,count(*) n FROM jobs GROUP BY status')},
                'processed': db.one('SELECT count(*) n FROM reviews WHERE analysis IS NOT NULL')['n'],
                'monitors': db.one('SELECT count(*) n FROM monitors WHERE enabled=1')['n'],
                'model_version': app.state.analyzer.version, 'model_ready': bool(app.state.analyzer.models),
                'pipeline_texts_per_second': throughput,
                'worker_heartbeat': float(heartbeat['value']) if heartbeat else None,
                'youtube_usage': db.all('SELECT * FROM quota ORDER BY day DESC LIMIT 7'),
                'quota_note': 'Запросы этого сервиса за сутки UTC; фактический остаток квоты проекта Google неизвестен.',
                'recent_errors': db.all('SELECT id,error,created FROM jobs WHERE error IS NOT NULL ORDER BY created DESC LIMIT 10')}

    app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')

    @app.get('/')
    def home():
        return FileResponse(ROOT / 'static/index.html')

    return app


app = create_app()
