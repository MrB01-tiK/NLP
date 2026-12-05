import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

import psutil
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analytics import summarize
from .config import ROOT, Settings
from .db import Database, dumps
from .nlp import Analyzer
from .sources import SOURCE_INFO, identify, parse_import, text_hash
from .worker import Worker


class Links(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=10)


class Login(BaseModel):
    token: str = Field(min_length=1, max_length=512)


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
        if path.startswith('/api/'):
            peer = request.client.host if request.client else 'unknown'
            key = (peer, 'login' if path == '/api/login' else 'api')
            now = time.monotonic()
            queue = limits.setdefault(key, deque())
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= (10 if path == '/api/login' else 180):
                return JSONResponse({'detail': 'Слишком много запросов. Повторите через минуту.'}, 429, headers={'Retry-After': '60'})
            queue.append(now)
            limits.move_to_end(key)
            while len(limits) > 4096:
                limits.popitem(last=False)
            origin = request.headers.get('origin')
            if request.method not in ('GET', 'HEAD') and origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
                return JSONResponse({'detail': 'Запрос с другого сайта запрещён.'}, 403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        if path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    def authenticated(request: Request):
        if len(settings.token) < 24:
            raise HTTPException(503, 'Администратор должен задать RIA_ADMIN_TOKEN длиной не менее 24 символов.')
        header = request.headers.get('authorization', '')
        if header.startswith('Bearer ') and secrets.compare_digest(header[7:].encode(), settings.token.encode()):
            return
        session = request.cookies.get('ria_session', '')
        try:
            expires, signature = session.split('.', 1)
            expected = hmac.new(settings.token.encode(), expires.encode(), hashlib.sha256).hexdigest()
            valid = secrets.compare_digest(signature, expected) and time.time() < int(expires)
        except (ValueError, OverflowError, TypeError):
            valid = False
        if not valid:
            raise HTTPException(401, 'Войдите с ключом администратора.')

    auth = [Depends(authenticated)]

    def object_or_404(object_id):
        obj = db.one('SELECT * FROM objects WHERE id=?', (object_id,))
        if not obj:
            raise HTTPException(404, 'Объект не найден.')
        return obj

    @app.get('/healthz')
    def health():
        return {'status': 'ok'}

    @app.post('/api/login')
    def login(body: Login):
        if len(settings.token) < 24:
            raise HTTPException(503, 'Задайте RIA_ADMIN_TOKEN на сервере (минимум 24 символа).')
        if not secrets.compare_digest(body.token.encode(), settings.token.encode()):
            raise HTTPException(401, 'Неверный ключ.')
        expires = str(int(time.time() + 12 * 3600))
        signature = hmac.new(settings.token.encode(), expires.encode(), hashlib.sha256).hexdigest()
        response = JSONResponse({'ok': True})
        response.set_cookie('ria_session', expires + '.' + signature, httponly=True, secure=settings.secure_cookie,
                            samesite='strict', max_age=12 * 3600, path='/api')
        return response

    @app.post('/api/logout')
    def logout():
        response = JSONResponse({'ok': True})
        response.delete_cookie('ria_session', path='/api')
        return response

    @app.get('/api/config', dependencies=auth)
    def configuration():
        return {'sources': SOURCE_INFO, 'youtube_configured': bool(settings.youtube_key), 'max_texts': settings.max_texts,
                'max_queue': settings.max_queue, 'monitor_intervals': [900, 1800, 3600, 21600, 43200, 86400],
                'model_ready': bool(app.state.analyzer.models), 'model_error': app.state.analyzer.error}

    @app.get('/api/detect', dependencies=auth)
    def detect(url: str):
        try:
            return identify(url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post('/api/jobs', dependencies=auth, status_code=202)
    def submit(body: Links):
        if not app.state.analyzer.models:
            raise HTTPException(503, app.state.analyzer.error)
        try:
            detected = [identify(url.strip()) for url in body.urls]
            for source in detected:
                if source['mode'] != 'api':
                    raise ValueError(source['reason'])
            if not settings.youtube_key:
                raise ValueError(SOURCE_INFO['youtube']['reason'])
            jobs, now = [], time.time()
            with db.connect() as c:
                c.execute('BEGIN IMMEDIATE')
                for source in detected:
                    row = c.execute('SELECT id FROM objects WHERE url=?', (source['url'],)).fetchone()
                    object_id = row[0] if row else uuid.uuid4().hex
                    if not row:
                        c.execute('INSERT INTO objects(id,source,url,title,kind,created,updated) VALUES(?,?,?,?,?,?,?)',
                                  (object_id, source['source'], source['url'], 'YouTube · ' + source['video_id'], 'comment', now, now))
                    jobs.append({'id': db.enqueue(object_id, settings.max_queue, c), 'object_id': object_id})
            return {'jobs': jobs}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post('/api/import', dependencies=auth, status_code=202)
    async def import_reviews(title: str = Form('Импорт отзывов', max_length=200), kind: str = Form('review'),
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
                c.execute('INSERT INTO objects(id,source,title,kind,created,updated) VALUES(?,?,?,?,?,?)', (object_id, 'import', title.strip() or 'Импорт', kind, now, now))
                job_id = db.enqueue(object_id, settings.max_queue, c)
                c.execute('UPDATE jobs SET collection=? WHERE id=?', (dumps(info), job_id))
                c.executemany('INSERT INTO reviews(object_id,external_id,text,text_hash,author,rating,likes,published,fetched) VALUES(?,?,?,?,?,?,?,?,?)',
                              [(object_id, r['external_id'], r['text'], text_hash(r['text']), r['author'], r['rating'], r['likes'], r['published'], now) for r in rows])
        except ValueError as exc:
            raise HTTPException(429, str(exc)) from None
        return {'object_id': object_id, 'id': job_id, 'collection': info}

    @app.get('/api/jobs', dependencies=auth)
    def jobs():
        return db.all('SELECT j.*,o.title FROM jobs j JOIN objects o ON o.id=j.object_id ORDER BY j.created DESC LIMIT 100')

    @app.post('/api/jobs/{job_id}/cancel', dependencies=auth)
    def cancel(job_id: str):
        if not db.execute("UPDATE jobs SET status='cancelled',stage='Отменено',finished=?,lease=NULL WHERE id=? AND status IN ('queued','running')", (time.time(), job_id)):
            raise HTTPException(409, 'Задача уже завершена или отсутствует.')
        return {'ok': True}

    @app.post('/api/objects/{object_id}/analyze', dependencies=auth, status_code=202)
    def reanalyze(object_id: str):
        object_or_404(object_id)
        try:
            return {'id': db.enqueue(object_id, settings.max_queue), 'object_id': object_id}
        except ValueError as exc:
            raise HTTPException(429, str(exc)) from None

    @app.get('/api/objects', dependencies=auth)
    def objects():
        return db.all('''SELECT o.*, (SELECT count(*) FROM reviews r WHERE r.object_id=o.id) AS texts,
            (SELECT status FROM jobs j WHERE j.object_id=o.id ORDER BY created DESC LIMIT 1) AS status
            FROM objects o ORDER BY updated DESC LIMIT 200''')

    @app.get('/api/objects/{object_id}', dependencies=auth)
    def detail(object_id: str):
        obj = object_or_404(object_id)
        obj['metadata'] = json.loads(obj['metadata'])
        obj['statistics'] = summarize(db, object_id)
        obj['history'] = [{'created': r['created'], 'statistics': json.loads(r['statistics'])} for r in db.all('SELECT created,statistics FROM snapshots WHERE object_id=? ORDER BY created DESC LIMIT 60', (object_id,))]
        return obj

    @app.get('/api/objects/{object_id}/reviews', dependencies=auth)
    def reviews(object_id: str, q: str = '', sentiment: str = '', language: str = '', emotion: str = '',
                rating: int | None = None, date_from: str = '', date_to: str = '', toxicity_min: float | None = None,
                offset: int = 0, limit: int = 50):
        object_or_404(object_id)
        if offset < 0 or not 1 <= limit <= 100 or len(q) > 200:
            raise HTTPException(422, 'Некорректные параметры страницы.')
        clauses, params = ['object_id=?'], [object_id]
        for field, value in [('sentiment', sentiment), ('language', language), ('emotion', emotion)]:
            if value:
                clauses.append(f"json_extract(analysis,'$.{field}')=?")
                params.append(value)
        if q:
            clauses.append("text LIKE ? ESCAPE '\\'")
            params.append('%' + q.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%')
        if rating is not None:
            clauses.append('rating=?')
            params.append(rating)
        for value, op in [(date_from, '>='), (date_to, '<=')]:
            if value:
                clauses.append(f'substr(published,1,10){op}?')
                params.append(value)
        if toxicity_min is not None:
            clauses.append("json_extract(analysis,'$.toxicity')>=?")
            params.append(toxicity_min)
        where = ' AND '.join(clauses)
        count = db.one('SELECT count(*) n FROM reviews WHERE ' + where, params)['n']
        rows = db.all('SELECT * FROM reviews WHERE ' + where + ' ORDER BY id LIMIT ? OFFSET ?', params + [limit, offset])
        for row in rows:
            row['analysis'] = json.loads(row['analysis']) if row['analysis'] else None
        return {'total': count, 'items': rows, 'offset': offset, 'limit': limit}

    @app.delete('/api/objects/{object_id}', dependencies=auth)
    def delete(object_id: str):
        object_or_404(object_id)
        if db.one("SELECT id FROM jobs WHERE object_id=? AND status='running'", (object_id,)):
            raise HTTPException(409, 'Дождитесь завершения активной задачи перед удалением.')
        db.execute('DELETE FROM objects WHERE id=?', (object_id,))
        app.state.analyzer.cache.clear()
        return {'ok': True}

    @app.get('/api/compare', dependencies=auth)
    def compare(ids: str):
        object_ids = list(dict.fromkeys(ids.split(',')))
        if not 2 <= len(object_ids) <= 6:
            raise HTTPException(422, 'Выберите от 2 до 6 объектов.')
        return [{'object': object_or_404(i), 'statistics': summarize(db, i)} for i in object_ids]

    @app.get('/api/monitors', dependencies=auth)
    def monitors():
        return db.all('SELECT m.*,o.title,o.url FROM monitors m JOIN objects o ON o.id=m.object_id ORDER BY next_run')

    @app.put('/api/monitors/{object_id}', dependencies=auth)
    def set_monitor(object_id: str, body: Monitor):
        obj = object_or_404(object_id)
        if obj['source'] != 'youtube':
            raise HTTPException(422, 'Мониторинг доступен для подключённого YouTube API.')
        if body.interval_seconds not in (900, 1800, 3600, 21600, 43200, 86400):
            raise HTTPException(422, 'Недопустимый интервал.')
        db.execute('INSERT INTO monitors VALUES(?,?,?,?) ON CONFLICT(object_id) DO UPDATE SET interval_seconds=excluded.interval_seconds,enabled=excluded.enabled,next_run=excluded.next_run',
                   (object_id, body.interval_seconds, int(body.enabled), time.time() + body.interval_seconds))
        return {'ok': True}

    @app.delete('/api/monitors/{object_id}', dependencies=auth)
    def delete_monitor(object_id: str):
        db.execute('DELETE FROM monitors WHERE object_id=?', (object_id,))
        return {'ok': True}

    @app.get('/api/notifications', dependencies=auth)
    def notifications():
        return db.all('SELECT * FROM notifications ORDER BY created DESC LIMIT 100')

    @app.post('/api/notifications/read', dependencies=auth)
    def read_notifications():
        db.execute('UPDATE notifications SET read=1')
        return {'ok': True}

    @app.get('/api/models', dependencies=auth)
    def models():
        benchmarks = []
        for path in settings.model_dir.glob('benchmark-*/metrics.json'):
            benchmarks.append(json.loads(path.read_text(encoding='utf-8')))
        return {'active': app.state.analyzer.manifest, 'error': app.state.analyzer.error, 'benchmarks': benchmarks}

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
