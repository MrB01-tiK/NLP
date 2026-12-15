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
               RIA_ADMIN_TOKEN='', RIA_AUTO_PREPARE='false', RIA_SECURE_COOKIE='false', YOUTUBE_API_KEY='')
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
            browser = p.chromium.launch(**({'channel':'msedge'} if sys.platform == 'win32' else {}), headless=True)
            page = browser.new_page(viewport={'width': 1440, 'height': 1050}, device_scale_factor=1)
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(base)
            page.locator('#link-form').wait_for()
            assert page.locator('input[type=password]').count() == 0
            assert page.request.get(base + '/api/status').status == 401
            page.locator('#availability').get_by_text('YouTube пока', exact=False).wait_for()
            page.screenshot(path=str(tmp_path / 'desktop-empty.png'), full_page=True, animations='disabled')
            page.locator('#import summary').click()
            page.locator('#import-title').fill('Реальный корпус RU / KK / EN')
            page.locator('#import-file').set_input_files({'name':'actual-corpus.json','mimeType':'application/json','buffer':json.dumps(rows,ensure_ascii=False).encode()})
            page.locator('#import-form button').click()
            page.get_by_role('heading', name='Реальный корпус RU / KK / EN', exact=True).wait_for(timeout=30000)
            assert page.locator('.stat strong').first.inner_text() == '3'
            assert page.locator('canvas').count() == 2
            assert page.evaluate('typeof Chart') == 'function'
            assert page.evaluate('Chart.getChart(document.querySelector("#sentiment-chart")).data.datasets[0].data.reduce((a,b)=>a+b,0)') == 3
            page.screenshot(path=str(tmp_path / 'desktop-result.png'), full_page=True, animations='disabled')
            page.reload()
            page.get_by_role('heading', name='Реальный корпус RU / KK / EN', exact=True).wait_for(timeout=15000)
            private = browser.new_context()
            visitor = private.new_page()
            visitor.goto(base)
            assert visitor.request.get(base + '/api/objects').json() == []
            private.close()
            page.locator('#url').fill('https://youtu.be/abcdefghijk')
            page.locator('#link-form button').click()
            page.locator('#message').wait_for(state='visible')
            assert 'YouTube' in page.locator('#message').inner_text()
            page.set_viewport_size({'width':390, 'height':844})
            page.screenshot(path=str(tmp_path / 'mobile-result.png'), full_page=True, animations='disabled')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.locator('#how > summary').click()
            page.get_by_role('heading', name='Реальное сравнение моделей').wait_for()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            assert not errors, errors
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
