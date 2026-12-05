"""Real browser checks against an isolated database and the actually trained models."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pytest

from reviewai.config import ROOT


def test_desktop_mobile_and_user_flows(tmp_path):
    playwright = pytest.importorskip('playwright.sync_api')
    if not (ROOT / 'models/active.txt').exists() or not (ROOT / 'data/training/reviews.jsonl').exists():
        pytest.skip('Browser integration needs real trained models and real corpus texts')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, RIA_DATA_DIR=str(tmp_path / 'runtime'), RIA_MODEL_DIR=str(ROOT / 'models'),
               RIA_ADMIN_TOKEN='browser-test-only-token-32-characters', RIA_SECURE_COOKIE='false', YOUTUBE_API_KEY='')
    server = subprocess.Popen([sys.executable, 'run.py', '--port', str(port)], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f'http://127.0.0.1:{port}'
        for _ in range(100):
            if server.poll() is not None:
                pytest.fail('Isolated test server failed to start')
            try:
                with urlopen(base + '/healthz', timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(.2)
        else:
            pytest.fail('Isolated server did not become healthy')
        rows, languages = [], set()
        with (ROOT / 'data/training/reviews.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row['language'] not in languages:
                    rows.append({'text': row['text'], 'rating': row['rating'], 'date': '2026-01-01'})
                    languages.add(row['language'])
                if len(languages) == 3:
                    break
        with playwright.sync_playwright() as p:
            browser = p.chromium.launch(channel='msedge', headless=True)
            page = browser.new_page(viewport={'width': 1440, 'height': 1050}, device_scale_factor=1)
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(base)
            page.locator('#admin-token').fill(env['RIA_ADMIN_TOKEN'])
            page.locator('#login-form button').click()
            page.get_by_text('Понимайте, что говорят люди.', exact=True).wait_for()
            page.locator('#link-form').wait_for()
            assert page.locator('.kpi-value').first.inner_text() == '0'
            page.screenshot(path=str(tmp_path / 'desktop-empty.png'), full_page=True, animations='disabled')
            object_ids = []
            for name in ['Проверка реального корпуса RU / KK / EN', 'Повторный независимый импорт для сравнения']:
                page.locator('nav a[data-page="reviews"]').click()
                page.locator('#import-title').fill(name)
                page.locator('#import-file').set_input_files({'name': 'actual-corpus.json', 'mimeType': 'application/json', 'buffer': json.dumps(rows, ensure_ascii=False).encode()})
                page.locator('#import-form button[type="submit"]').click()
                page.wait_for_url('**/#history')
                for _ in range(40):
                    objects = page.request.get(base + '/api/objects').json()
                    found = next((o for o in objects if o['title'] == name), None)
                    if found and found['status'] == 'completed':
                        object_ids.append(found['id'])
                        break
                    time.sleep(.2)
                else:
                    pytest.fail('Real corpus analysis did not finish')
                page.evaluate('() => pollUpdates()')
                assert page.locator('table .tag.green').count() >= 1
            page.goto(base + '/#detail/' + object_ids[0])
            page.locator('#review-list article').first.wait_for()
            assert page.locator('#review-list article').count() == 3
            assert page.locator('canvas').count() == 7
            assert page.evaluate('typeof Chart') == 'function'
            page.locator('#evidence-tabs button[data-evidence="top_likes"]').click()
            assert page.locator('#evidence-list article').count() == 3
            page.locator('#f-q').fill('___not_a_real_word___')
            page.locator('#filters button').click()
            page.get_by_text('Нет текстов по выбранным условиям', exact=True).wait_for()
            page.locator('#f-q').fill('')
            page.locator('#filters button').click()
            page.locator('#review-list article').first.wait_for()
            page.screenshot(path=str(tmp_path / 'desktop-analysis.png'), full_page=True, animations='disabled')
            page.locator('nav a[data-page="compare"]').click()
            page.locator('input[name="objects"]').nth(0).check()
            page.locator('input[name="objects"]').nth(1).check()
            page.locator('#compare-form button').click()
            page.locator('#comparison-chart').wait_for()
            assert page.locator('#comparison-result tbody tr').count() >= 8
            for section in ['monitoring', 'models', 'server', 'settings', 'youtube', 'history']:
                page.locator(f'nav a[data-page="{section}"]').click()
                page.wait_for_url('**/#' + section)
                page.locator('#page-content .loading').wait_for(state='hidden')
                assert not page.get_by_text('Не удалось загрузить данные', exact=True).count()
            page.locator('#notifications-button').click()
            page.locator('#notification-dialog[open]').wait_for()
            page.locator('#read-notifications').click()
            page.locator('#close-notifications').click()
            page.set_viewport_size({'width': 390, 'height': 844})
            page.goto(base + '/#home')
            page.locator('#link-form').wait_for()
            page.screenshot(path=str(tmp_path / 'mobile-home.png'), full_page=True, animations='disabled')
            assert page.locator('#sidebar').evaluate('(element) => element.getBoundingClientRect().right') <= 1
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), page.evaluate("Array.from(document.querySelectorAll('body *')).filter(e=>e.getBoundingClientRect().right>innerWidth+2).slice(0,15).map(e=>[e.tagName,e.className,e.getBoundingClientRect().right])")
            page.locator('#menu-button').click()
            page.locator('nav a[data-page="reviews"]').click()
            page.locator('#import-form').wait_for()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.screenshot(path=str(tmp_path / 'mobile-import.png'), full_page=True, animations='disabled')
            assert page.locator('#sidebar').evaluate('(element) => element.getBoundingClientRect().right') <= 1
            page.goto(base + '/#detail/' + object_ids[0])
            page.locator('#review-list article').first.wait_for()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.screenshot(path=str(tmp_path / 'mobile-analysis.png'), full_page=True, animations='disabled')
            for object_id in object_ids:
                assert page.request.delete(base + '/api/objects/' + object_id).status == 200
            page.locator('#logout').click()
            page.locator('#login-dialog[open]').wait_for()
            assert page.request.get(base + '/api/status').status == 401
            assert errors == [], errors
            browser.close()
            print('Browser screenshots:', tmp_path)
    finally:
        server.terminate()
        server.wait(timeout=15)
