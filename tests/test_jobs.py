"""Stuck-progress regressions: restart, stalled running jobs, and no revival of failed jobs."""
import asyncio
import time

import pytest

from reviewai.db import Database
from reviewai.worker import Worker


@pytest.fixture
def db(tmp_path):
    value = Database(tmp_path / 'jobs.sqlite3')
    value.initialize()
    yield value


def make_object(db, object_id):
    now = time.time()
    db.execute('INSERT INTO objects(id,source,title,kind,created,updated,owner_id) VALUES(?,?,?,?,?,?,?)',
               (object_id, 'steam', 'Fixture', 'review', now, now, 'owner'))


def job_row(db, job_id):
    return db.one('SELECT status,stage,error,finished FROM jobs WHERE id=?', (job_id,))


def test_restart_fails_jobs_left_queued_or_running(db):
    make_object(db, 'a')
    make_object(db, 'b')
    running = db.enqueue('a')
    queued = db.enqueue('b')
    db.execute("UPDATE jobs SET status='running',stage='Получение данных: 1168' WHERE id=?", (running,))

    assert db.fail_interrupted() == 2

    for job_id in (running, queued):
        row = job_row(db, job_id)
        assert row['status'] == 'failed' and row['stage'] == 'Ошибка'
        assert 'перезапущен' in row['error'] and row['finished']


def test_stalled_job_is_failed_even_with_live_heartbeat(db):
    make_object(db, 'stuck')
    job_id = db.enqueue('stuck')
    db.claim()  # running, lease in the future
    db.execute('UPDATE jobs SET progressed=? WHERE id=?', (time.time() - 3600, job_id))
    db.execute('UPDATE jobs SET lease=? WHERE id=?', (time.time() + 120, job_id))  # heartbeat still renewing

    assert db.fail_stalled(600) == 1

    row = job_row(db, job_id)
    assert row['status'] == 'failed' and 'Нет обновлений' in row['error']


def test_progress_keeps_a_slow_job_alive(db):
    make_object(db, 'slow')
    job_id = db.enqueue('slow')
    db.claim()
    db.execute('UPDATE jobs SET progressed=? WHERE id=?', (time.time() - 3600, job_id))
    worker = Worker(None, db, None)

    worker.progress(job_id, 'Анализ тональности и тем: 64 / 2000', 40)

    assert db.fail_stalled(600) == 0
    assert job_row(db, job_id)['status'] == 'running'


def test_failed_job_cannot_be_revived_by_a_late_progress_call(db):
    make_object(db, 'gone')
    job_id = db.enqueue('gone')
    db.claim()
    db.fail_interrupted()
    worker = Worker(None, db, None)

    with pytest.raises(asyncio.CancelledError):
        worker.progress(job_id, 'Получение данных: 1168', 20)
    assert job_row(db, job_id)['status'] == 'failed'


def test_retry_does_not_inherit_old_progress_time(db):
    make_object(db, 'retry')
    job_id = db.enqueue('retry')
    db.claim()
    db.execute("UPDATE jobs SET status='queued',progressed=? WHERE id=?", (time.time() - 3600, job_id))

    claimed = db.claim()
    assert claimed['id'] == job_id
    assert db.fail_stalled(600) == 0  # claim resets the progress timestamp
