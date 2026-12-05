#!/bin/sh
set -eu
printf 'Kernel / CPU architecture: '
uname -sm
printf '\nPID 1: '
ps -p 1 -o comm=
printf '\nCPU cores: '
getconf _NPROCESSORS_ONLN
printf '\nMemory:\n'
if command -v free >/dev/null 2>&1; then free -h; else cat /proc/meminfo; fi
printf '\nDisk:\n'
df -h .
printf '\nPython:\n'
python3 --version
python3 -c 'import sys,sqlite3,platform; assert (3,10) <= sys.version_info[:2] <= (3,13), "Use Python 3.10-3.13 for this dependency set"; print("SQLite:",sqlite3.sqlite_version,"CPU:",platform.machine())'
printf '\nProcess manager:\n'
if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
    printf 'systemd is running\n'
else
    printf 'systemd is unavailable; use Supervisor. In Termux/proot, Android may still stop the host app.\n'
fi
printf '\nInstalled project libraries:\n'
if [ -x .venv/bin/python ]; then .venv/bin/python -m pip show fastapi scikit-learn torch transformers || true; fi

if [ -x .venv/bin/python ]; then
    .venv/bin/python - <<'PY'
import importlib.util, platform, sqlite3, sys
print('Runtime:', platform.platform(), sys.version.split()[0])
for name in ['numpy', 'scipy', 'sklearn', 'psutil', 'fastapi']:
    module = __import__(name)
    print(name, getattr(module, '__version__', 'installed'))
if importlib.util.find_spec('torch'):
    import torch
    torch.set_num_threads(3)
    print('torch', torch.__version__, 'CPU tensor:', (torch.ones(2) + 1).tolist())
if importlib.util.find_spec('transformers'):
    import transformers
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    print('transformers', transformers.__version__)
from reviewai.prepare import temperature
print('Accessible thermal sensor:', temperature())
print('SQLite JSON:', sqlite3.connect(':memory:').execute("select json_extract('{\"a\":1}', '$.a')").fetchone()[0])
PY
fi
