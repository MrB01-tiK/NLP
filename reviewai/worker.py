import asyncio
import hashlib
import json
import logging
import time

import httpx

from .analytics import summarize
from .db import dumps
from .adapters import BY_KEY, ADAPTERS, Collection, SourceError, identify
from .sources import YouTube

API_SOURCES = {a.key for a in ADAPTERS if a.mode == 'api' and a.key != 'youtube'}

log = logging.getLogger('reviewai')


class Worker:
    def __init__(self, settings, db, analyzer):
        self.settings, self.db, self.analyzer = settings, db, analyzer
        self.stop = asyncio.Event()

    def progress(self, job_id, stage, progress):
        if self.stop.is_set():
            raise asyncio.CancelledError()
        now = time.time()
        if not self.db.execute('UPDATE jobs SET stage=?,progress=?,lease=?,progressed=? WHERE id=? AND status=\'running\'',
                               (stage, progress, now + 120, now, job_id)):
            raise asyncio.CancelledError()

    def save_reviews(self, job, rows):
        with self.db.connect() as c:
            for r in rows:
                if not r['text'].strip():
                    continue
                fingerprint = hashlib.sha256(r['text'].encode()).hexdigest()
                c.execute('''INSERT INTO reviews(object_id,external_id,text,text_hash,author,rating,likes,published,parent_id,seen_job,fetched)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(object_id,external_id) DO UPDATE SET
                    text=excluded.text, text_hash=excluded.text_hash, author=excluded.author,rating=excluded.rating,
                    likes=excluded.likes,published=excluded.published,parent_id=excluded.parent_id,
                    seen_job=excluded.seen_job,fetched=excluded.fetched,
                    analysis=CASE WHEN reviews.text_hash=excluded.text_hash THEN reviews.analysis ELSE NULL END,
                    model_version=CASE WHEN reviews.text_hash=excluded.text_hash THEN reviews.model_version ELSE NULL END''',
                          (job['object_id'], r['external_id'], r['text'], fingerprint, r.get('author'), r.get('rating'),
                           r.get('likes', 0), r.get('published'), r.get('parent_id'), job['id'], time.time()))

    async def heartbeat(self, job_id):
        while True:
            self.db.execute('UPDATE jobs SET lease=? WHERE id=? AND status=\'running\'', (time.time() + 120, job_id))
            self.db.execute("INSERT OR REPLACE INTO runtime VALUES('heartbeat',?)", (str(time.time()),))
            await asyncio.sleep(20)

    async def process(self, job):
        obj = self.db.one('SELECT * FROM objects WHERE id=?', (job['object_id'],))
        if not obj:
            return
        partial_error = None
        collection = json.loads(job['collection'])
        if obj['source'] == 'youtube' or obj['source'] in API_SOURCES:
            limit = self.settings.max_texts
            if obj['source'] == 'youtube':
                self.progress(job['id'], 'Подключение к YouTube', 5)
                adapter = YouTube(self.settings.youtube_key, self.db, self.settings.youtube_budget, limit)
                stream, info = adapter.collect(identify(obj['url'])['identifier']), adapter.info
                metadata = lambda: adapter.metadata
            else:
                source = BY_KEY[obj['source']]
                self.progress(job['id'], f'Подключение: {source.name}', 5)
                ctx = Collection(limit=limit)
                stream, info = source.collect(identify(obj['url'])['identifier'], ctx, self.settings), ctx.info
                metadata = lambda: ctx.metadata
            try:
                async for rows in stream:
                    self.progress(job['id'], f"Собрано {info['received']} из {limit}", 20)
                    self.save_reviews(job, rows)
            except SourceError as exc:
                if not info['received']:
                    raise
                partial_error = str(exc)
            collection = info
            if partial_error:
                collection['error'] = partial_error
            self.db.execute('UPDATE objects SET title=?,metadata=?,updated=? WHERE id=?',
                            (metadata().get('title', obj['title']), dumps(metadata()), time.time(), obj['id']))
            # A complete traversal replaces the old snapshot, including deleted comments.
            # Partial traversals retain older records until their TTL, explicitly reported.
            if collection.get('complete'):
                self.db.execute('DELETE FROM reviews WHERE object_id=? AND (seen_job IS NULL OR seen_job<>?)', (obj['id'], job['id']))
            else:
                collection['older_records_retained'] = self.db.one('SELECT count(*) n FROM reviews WHERE object_id=? AND seen_job<>?', (obj['id'], job['id']))['n']
        self.db.execute('UPDATE jobs SET collection=? WHERE id=?', (dumps(collection), job['id']))
        self.progress(job['id'], 'Очистка текста', 30)
        total = self.db.one('SELECT count(*) n FROM reviews WHERE object_id=?', (obj['id'],))['n']
        processed, after = 0, 0
        start = time.perf_counter()
        while True:
            rows = self.db.all('SELECT id,text,model_version,analysis FROM reviews WHERE object_id=? AND id>? ORDER BY id LIMIT 64', (obj['id'], after))
            if not rows:
                break
            self.progress(job['id'], f'Анализируем: {processed} из {total}', 35 + int(processed / max(1, total) * 50))
            pending = [r for r in rows if not r['analysis'] or r['model_version'] != self.analyzer.version]
            if pending:
                outputs = await asyncio.to_thread(self.analyzer.analyze, [r['text'] for r in pending], obj['kind'])
                with self.db.connect() as c:
                    c.executemany('UPDATE reviews SET analysis=?,model_version=? WHERE id=?',
                                  [(dumps(a), self.analyzer.version, r['id']) for r, a in zip(pending, outputs)])
            processed += len(rows)
            after = rows[-1]['id']
        self.progress(job['id'], 'Формирование статистики', 90)
        previous = self.db.one('SELECT statistics FROM snapshots WHERE object_id=? ORDER BY created DESC LIMIT 1', (obj['id'],))
        stats = await asyncio.to_thread(summarize, self.db, obj['id'])
        elapsed = time.perf_counter() - start
        collection['analysis_seconds'] = elapsed
        collection['processed_texts'] = processed
        collection['texts_per_second'] = processed / elapsed if elapsed else None
        now = time.time()
        with self.db.connect() as c:
            changed = c.execute("UPDATE jobs SET status=?,stage=?,progress=100,finished=?,lease=NULL,error=?,collection=? WHERE id=? AND status='running'",
                      ('partial' if partial_error else 'completed', 'Готово с ограничениями' if partial_error else 'Готово',
                       now, partial_error, dumps(collection), job['id'])).rowcount
            if not changed:
                return  # Отмена во время подсчёта статистики не должна превращаться в completed.
            c.execute('INSERT OR REPLACE INTO snapshots(object_id,job_id,created,statistics) VALUES(?,?,?,?)', (obj['id'], job['id'], now, dumps(stats)))
            c.execute('UPDATE objects SET updated=? WHERE id=?', (now, obj['id']))
        if previous and stats['processed'] >= 20:
            old = json.loads(previous['statistics'])
            if set(old.get('model_versions', {})) != set(stats['model_versions']):
                return  # Changes in classifier versions are not evidence of changed opinions.
            old_neg = sum(old['sentiments'].get(s, 0) for s in ('negative', 'very_negative')) / max(1, old['processed'])
            new_neg = sum(stats['sentiments'].get(s, 0) for s in ('negative', 'very_negative')) / stats['processed']
            if old['processed'] >= 20 and new_neg - old_neg >= .1:
                await self.notify(obj['id'], f"Доля негативных текстов выросла с {old_neg:.0%} до {new_neg:.0%}. Размеры выборок: {old['processed']} → {stats['processed']}. Причинная связь не установлена.")
            for aspect, data in stats['aspects'].items():
                n = data['counts'].get('negative', 0)
                before = old.get('aspects', {}).get(aspect, {}).get('counts', {}).get('negative', 0)
                if n - before >= 5:
                    await self.notify(obj['id'], f'Рост числа негативных упоминаний «{aspect}»: {before} → {n}. Аспектная классификация экспериментальна.')

    async def notify(self, object_id, message):
        import os
        self.db.execute('INSERT INTO notifications(object_id,created,message) VALUES(?,?,?)', (object_id, time.time(), message))
        token, chat = os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID')
        if token and chat:
            try:
                async with httpx.AsyncClient(timeout=10, trust_env=False, follow_redirects=False) as client:
                    response = await client.post(f'https://api.telegram.org/bot{token}/sendMessage', json={'chat_id': chat, 'text': message})
                    if response.status_code != 200:
                        log.warning('Telegram notification failed: HTTP %s', response.status_code)
            except httpx.HTTPError:
                log.warning('Telegram notification unavailable')

    async def run(self):
        cleanup_at, stall_check_at = 0, 0
        while not self.stop.is_set():
            job = None
            try:
                self.db.execute("INSERT OR REPLACE INTO runtime VALUES('heartbeat',?)", (str(time.time()),))
                if time.time() >= stall_check_at:
                    self.db.fail_stalled(self.settings.job_stall_seconds)
                    stall_check_at = time.time() + 30
                if time.time() >= cleanup_at:
                    self.db.expire_youtube()
                    self.analyzer.cache.clear()
                    cleanup_at = time.time() + 3600
                self.db.schedule(self.settings.max_queue)
                job = self.db.claim()
                if not job:
                    try:
                        await asyncio.wait_for(self.stop.wait(), timeout=2)
                    except asyncio.TimeoutError:
                        pass
                    continue
                heartbeat = asyncio.create_task(self.heartbeat(job['id']))
                try:
                    await self.process(job)
                finally:
                    heartbeat.cancel()
                    await asyncio.gather(heartbeat, return_exceptions=True)
            except asyncio.CancelledError:
                if job:
                    self.db.execute("UPDATE jobs SET status='queued',stage='Возобновление',lease=NULL WHERE id=? AND status='running'", (job['id'],))
                if self.stop.is_set():
                    break
            except Exception as exc:
                # No HTTP request URLs or credentials in logs or persisted messages.
                message = str(exc) if isinstance(exc, (SourceError, RuntimeError)) else 'Внутренняя ошибка обработки. Проверьте журнал сервиса.'
                log.error('Job failed: %s', type(exc).__name__)
                if job:
                    retry = isinstance(exc, SourceError) and exc.retryable and job['attempts'] < 3
                    self.db.execute('UPDATE jobs SET status=?,stage=?,error=?,available=?,lease=NULL,finished=? WHERE id=?',
                                    ('queued' if retry else 'failed', 'Повторная попытка' if retry else 'Ошибка', message,
                                     time.time() + 30 * 2 ** job['attempts'], None if retry else time.time(), job['id']))
                else:
                    await asyncio.sleep(2)
