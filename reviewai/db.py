import json
import sqlite3
import time
import uuid
from contextlib import contextmanager


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Database:
    def __init__(self, path):
        self.path = str(path)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    def initialize(self):
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
            CREATE TABLE IF NOT EXISTS objects (
                id TEXT PRIMARY KEY, source TEXT NOT NULL, url TEXT UNIQUE,
                title TEXT NOT NULL, kind TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}',
                created REAL NOT NULL, updated REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
                status TEXT NOT NULL DEFAULT 'queued', stage TEXT NOT NULL DEFAULT 'В очереди',
                progress INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
                available REAL NOT NULL, lease REAL, created REAL NOT NULL, finished REAL,
                error TEXT, collection TEXT NOT NULL DEFAULT '{}');
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs(object_id)
                WHERE status IN ('queued','running');
            CREATE INDEX IF NOT EXISTS job_queue ON jobs(status, available);
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY, object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
                external_id TEXT NOT NULL, text TEXT NOT NULL, text_hash TEXT NOT NULL,
                author TEXT, rating REAL, likes INTEGER NOT NULL DEFAULT 0,
                published TEXT, parent_id TEXT, analysis TEXT, model_version TEXT,
                seen_job TEXT, fetched REAL NOT NULL,
                UNIQUE(object_id, external_id));
            CREATE INDEX IF NOT EXISTS review_object ON reviews(object_id, id);
            CREATE INDEX IF NOT EXISTS review_expiry ON reviews(fetched);
            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY, object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
                job_id TEXT UNIQUE, created REAL NOT NULL, statistics TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS monitors (
                object_id TEXT PRIMARY KEY REFERENCES objects(id) ON DELETE CASCADE,
                interval_seconds INTEGER NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
                next_run REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY, object_id TEXT REFERENCES objects(id) ON DELETE CASCADE,
                created REAL NOT NULL, message TEXT NOT NULL, read INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS quota (day TEXT PRIMARY KEY, units INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS runtime (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            # Старые записи сохраняются, но доступны только администратору.
            if 'owner_id' not in {r['name'] for r in c.execute('PRAGMA table_info(objects)')}:
                c.execute('PRAGMA foreign_keys=OFF')
                c.execute('BEGIN IMMEDIATE')
                c.execute("""CREATE TABLE objects_new (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, url TEXT,
                    title TEXT NOT NULL, kind TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}',
                    created REAL NOT NULL, updated REAL NOT NULL,
                    owner_id TEXT NOT NULL DEFAULT '', UNIQUE(owner_id,url))""")
                c.execute('INSERT INTO objects_new SELECT *,\'\' FROM objects')
                c.execute('DROP TABLE objects')
                c.execute('ALTER TABLE objects_new RENAME TO objects')
                if c.execute('PRAGMA foreign_key_check').fetchone():
                    raise ValueError('Database migration failed: foreign keys')
                c.commit()
                c.execute('PRAGMA foreign_keys=ON')
            c.execute('CREATE INDEX IF NOT EXISTS object_owner ON objects(owner_id)')
            # Last time the worker reported real progress; the lease alone is renewed by the heartbeat even when a job is stuck.
            if 'progressed' not in {r['name'] for r in c.execute('PRAGMA table_info(jobs)')}:
                c.execute('ALTER TABLE jobs ADD COLUMN progressed REAL')
            c.execute('PRAGMA user_version=2')

    def all(self, sql, args=()):
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, args)]

    def one(self, sql, args=()):
        rows = self.all(sql, args)
        return rows[0] if rows else None

    def execute(self, sql, args=()):
        with self.connect() as c:
            return c.execute(sql, args).rowcount

    def enqueue(self, object_id, limit=50, con=None):
        if con is None:
            with self.connect() as c:
                c.execute("BEGIN IMMEDIATE")
                return self.enqueue(object_id, limit, c)
        existing = con.execute("SELECT id FROM jobs WHERE object_id=? AND status IN ('queued','running')", (object_id,)).fetchone()
        if existing:
            return existing[0]
        count = con.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
        if count >= limit:
            raise ValueError("Очередь заполнена. Повторите позже.")
        job_id, now = uuid.uuid4().hex, time.time()
        previous = con.execute('SELECT collection FROM jobs WHERE object_id=? ORDER BY created DESC LIMIT 1', (object_id,)).fetchone()
        con.execute("INSERT INTO jobs(id,object_id,available,created,collection) VALUES(?,?,?,?,?)", (job_id, object_id, now, now, previous[0] if previous else '{}'))
        return job_id

    def fail_interrupted(self, message='Сервер был перезапущен. Запустите анализ снова.'):
        # At startup nothing is really running: any job left queued or running belongs to a previous process.
        with self.connect() as c:
            return c.execute("UPDATE jobs SET status='failed',stage='Ошибка',error=?,finished=?,lease=NULL "
                             "WHERE status IN ('queued','running')", (message, time.time())).rowcount

    def fail_stalled(self, timeout_seconds):
        # A running job with no real progress for too long is failed, even if its heartbeat is still alive.
        now = time.time()
        message = f'Нет обновлений задачи {timeout_seconds // 60} мин. Попробуйте снова.'
        with self.connect() as c:
            return c.execute("UPDATE jobs SET status='failed',stage='Ошибка',error=?,finished=?,lease=NULL "
                             "WHERE status='running' AND COALESCE(progressed, created) < ?", (message, now, now - timeout_seconds)).rowcount

    def claim(self):
        now = time.time()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("UPDATE jobs SET status='queued',stage='Восстановление после сбоя',lease=NULL WHERE status='running' AND lease<?", (now,))
            row = c.execute("SELECT * FROM jobs WHERE status='queued' AND available<=? ORDER BY created LIMIT 1", (now,)).fetchone()
            if not row:
                return None
            c.execute("UPDATE jobs SET status='running',attempts=attempts+1,lease=?,progressed=?,error=NULL WHERE id=?", (now + 120, now, row['id']))
            return dict(c.execute("SELECT * FROM jobs WHERE id=?", (row['id'],)).fetchone())

    def schedule(self, limit):
        now = time.time()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            rows = c.execute("SELECT * FROM monitors WHERE enabled=1 AND next_run<=?", (now,)).fetchall()
            for row in rows:
                try:
                    self.enqueue(row['object_id'], limit, c)
                except ValueError:
                    break
                c.execute("UPDATE monitors SET next_run=? WHERE object_id=?", (now + row['interval_seconds'], row['object_id']))

    def reserve_quota(self, day, budget):
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("INSERT OR IGNORE INTO quota VALUES(?,0)", (day,))
            if c.execute("SELECT units FROM quota WHERE day=?", (day,)).fetchone()[0] >= budget:
                return False
            c.execute("UPDATE quota SET units=units+1 WHERE day=?", (day,))
            return True

    def expire_youtube(self):
        # Delete old API data AND derived snapshots; unavailable/deleted items cannot live forever.
        cutoff = time.time() - 29 * 86400
        with self.connect() as c:
            c.execute("DELETE FROM snapshots WHERE object_id IN (SELECT DISTINCT object_id FROM reviews WHERE fetched<? AND object_id IN (SELECT id FROM objects WHERE source='youtube'))", (cutoff,))
            c.execute("DELETE FROM reviews WHERE fetched<? AND object_id IN (SELECT id FROM objects WHERE source='youtube')", (cutoff,))
            c.execute("DELETE FROM snapshots WHERE created<? AND object_id IN (SELECT id FROM objects WHERE source='youtube')", (cutoff,))
            c.execute("UPDATE objects SET metadata='{}', title='YouTube' WHERE updated<? AND source='youtube'", (cutoff,))
            c.execute("UPDATE jobs SET collection='{}' WHERE created<? AND object_id IN (SELECT id FROM objects WHERE source='youtube')", (cutoff,))
            c.execute("DELETE FROM notifications WHERE created<?", (cutoff,))
