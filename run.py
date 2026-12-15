"""Single-process server entrypoint; environment overrides local .env."""
import argparse
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env():
    file = ROOT / '.env'
    if file.exists():
        for line in file.read_text(encoding='utf-8-sig').splitlines():
            if line.strip() and not line.lstrip().startswith('#'):
                key, separator, value = line.partition('=')
                if not separator or not key.strip().replace('_', '').isalnum():
                    raise ValueError('Invalid .env assignment')
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Review Intelligence AI')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--init', action='store_true', help='Create a private .env with a random admin token; never overwrite')
    parser.add_argument('--exam', action='store_true', help='Serve the saved exam transformer without training')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.init:
        file = ROOT / '.env'
        if file.exists():
            raise SystemExit('.env already exists; preserved without changes.')
        with file.open('x', encoding='utf-8') as f:
            f.write('RIA_ADMIN_TOKEN=' + secrets.token_urlsafe(32) + '\nYOUTUBE_API_KEY=\nRIA_SECURE_COOKIE=false\nRIA_CPU_THREADS=3\n')
        file.chmod(0o600)
        print('Created .env. Read RIA_ADMIN_TOKEN locally; it is not printed or sent anywhere.')
    else:
        load_env()
        if args.exam:
            os.environ['RIA_MODEL_DIR'] = str(ROOT / 'models/exam')
            os.environ['RIA_AUTO_PREPARE'] = 'false'
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ.setdefault(name, os.getenv('RIA_CPU_THREADS', '3'))
        from reviewai.prepare import ensure_models
        ensure_models()
        import uvicorn
        uvicorn.run('reviewai.app:app', host=args.host, port=args.port, workers=1,
                    limit_concurrency=24, backlog=64, timeout_keep_alive=5,
                    timeout_graceful_shutdown=90, access_log=False, proxy_headers=True,
                    forwarded_allow_ips='127.0.0.1,::1')
