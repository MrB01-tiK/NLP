"""Серверная подготовка: отдельные процессы последовательно, HTTP не запускает обучение."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import psutil
from threadpoolctl import threadpool_limits

from .config import Settings
from .training import make_model, metrics, normalized, split_rows
from .nlp import sha256_file

# Проверенные головы классификации, а не случайные Linear-слои базовых BERT.
CHECKPOINTS = {
    'distilbert': ('lxyuan/distilbert-base-multilingual-cased-sentiments-student',
                   'cf991100d706c13c0a080c097134c05b7f436c45'),
    'xlm-roberta': ('cardiffnlp/twitter-xlm-roberta-base-sentiment',
                    'f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8'),
}
NAMES = {'svm': 'TF-IDF + Linear SVM', 'distilbert': 'DistilBERT', 'xlm-roberta': 'XLM-RoBERTa'}


@contextmanager
def preparation_lock(directory):
    # ОС освобождает блокировку при аварии; PID-файл не может навсегда заблокировать запуск.
    with (directory / 'preparation.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            if not lock.read(1):
                lock.write(b'0')
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def temperature():
    values = []
    for path in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:
            value = float(path.read_text().strip())
            value = value / 1000 if value > 1000 else value
            if 0 < value < 150:
                values.append(value)
        except (OSError, ValueError):
            pass
    return max(values) if values else None


def corpus(directory):
    from .datasets import prepare
    needed = ['reviews.jsonl', 'go_train.tsv', 'go_dev.tsv', 'go_test.tsv', 'go_emotions.txt', 'go_sentiment_mapping.json', 'provenance.json']
    if not all((directory / filename).exists() for filename in needed):
        prepare(directory, 18000)
    # Итерация файла разделяет только строки JSONL, сохраняя U+2028 внутри отзывов.
    with (directory / 'reviews.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    emotions = (directory / 'go_emotions.txt').read_text(encoding='utf-8').splitlines()
    mapping = json.loads((directory / 'go_sentiment_mapping.json').read_text(encoding='utf-8'))
    label_by_emotion = {e: label for label, names in mapping.items() for e in names}
    for filename, split in [('train', 'train'), ('dev', 'validation'), ('test', 'test')]:
        with (directory / f'go_{filename}.tsv').open(encoding='utf-8', newline='') as stream:
            for text, labels, _ in csv.reader(stream, delimiter='\t'):
                sentiments = {label_by_emotion.get(emotions[int(i)], 'ambiguous') for i in labels.split(',')}
                if len(sentiments) == 1 and 'ambiguous' not in sentiments:
                    rows.append({'text': text, 'label': next(iter(sentiments)), 'language': 'en',
                                 'source': 'goemotions', 'split': split, 'rating': None})
    # Все архитектуры получают ровно одни и те же непересекающиеся тексты.
    return split_rows(rows)


def fine_tune(predictor, splits, output):
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model, tokenizer = predictor.model, predictor.tokenizer
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    labels = {name: i for i, name in enumerate(predictor.classes_)}

    def collate(rows):
        inputs = tokenizer([r['text'] for r in rows], padding=True, truncation=True, max_length=128, return_tensors='pt')
        inputs['labels'] = torch.tensor([labels[r['label']] for r in rows])
        return inputs

    loader = DataLoader(splits['train'], batch_size=2, shuffle=True, collate_fn=collate, num_workers=0)
    best_score, history = -1, []
    for epoch in range(2):
        model.train()
        for inputs in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        validation = metrics(predictor, splits['validation'])
        history.append({'epoch': epoch + 1, 'validation_macro_f1': validation['macro_f1']})
        if validation['macro_f1'] > best_score:
            best_score = validation['macro_f1']
            model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)
    return history


def stage(name, settings):
    splits = corpus(settings.data_dir / 'training')
    fingerprint = hashlib.sha256(json.dumps({s: [(normalized(r['text']), r['label'], r['language']) for r in rows]
                                           for s, rows in splits.items()}, ensure_ascii=False).encode()).hexdigest()
    folder = settings.model_dir / ('.preparing-' + name)
    folder.mkdir(exist_ok=True)
    start = time.perf_counter()
    info = {'id': name, 'name': NAMES[name], 'status': 'ready', 'dataset_hash': fingerprint,
            'splits': {s: len(rows) for s, rows in splits.items()}, 'seed': 42,
            'host': {'system': platform.system(), 'architecture': platform.machine(), 'python': platform.python_version()},
            'memory_note': 'rss_mb: память процесса после оценки; peak_rss_mb: максимум с опросом раз в секунду.'}
    if name == 'svm':
        model = make_model('svm', 1)
        model.fit([r['text'] for r in splits['train']], [r['label'] for r in splits['train']])
        joblib.dump(model, folder / 'sentiment.joblib', compress=3)
        info['training'] = 'trained'
    else:
        from huggingface_hub import snapshot_download
        from .nlp import TransformerPredictor
        checkpoint, revision = CHECKPOINTS[name]
        cache = settings.data_dir / 'huggingface'
        patterns = ['config.json', '*token*', 'vocab.txt', '*.model', '*.json']
        # XLM-T публикует pytorch_model.bin. Transformers + torch>=2.6 загружает weights_only.
        patterns += ['model.safetensors'] if name == 'distilbert' else ['pytorch_model.bin']
        path = snapshot_download(checkpoint, revision=revision, cache_dir=cache, allow_patterns=patterns)
        model = TransformerPredictor(path, settings.threads)
        info.update(checkpoint=checkpoint, revision=revision, training='pretrained_sentiment')
        # AdamW требует веса, градиенты, два состояния и память активаций. Swap не считаем RAM.
        estimate = sum(p.numel() for p in model.model.parameters()) * 24 + 2 * 1024**3
        available = min(psutil.virtual_memory().available, int(os.getenv('RIA_MEMORY_LIMIT_MB', '4200')) * 1024**2)
        info['estimated_finetune_ram_mb'] = round(estimate / 1024**2)
        if estimate < available:
            info['epochs'] = fine_tune(model, splits, folder)
            del model
            import gc
            gc.collect()
            model = TransformerPredictor(str(folder), settings.threads)
            info['training'] = 'finetuned'
        else:
            info['training_note'] = 'Оценка памяти дообучения превышает доступный бюджет. Проверяется готовый sentiment-checkpoint.'
            model.model.save_pretrained(folder, safe_serialization=True)
            model.tokenizer.save_pretrained(folder)
        info.update(batch_size=2, max_length=128, learning_rate=2e-5)
    info['preparation_seconds'] = time.perf_counter() - start
    # Критерий выбора — validation. Test публикуется после фиксации весов, без подбора на нём.
    info['validation'] = metrics(model, splits['validation'])
    info['test'] = metrics(model, splits['test'])
    version = 'main-' + name + '-' + str(time.time_ns())
    info['folder'] = version
    artifacts = {p.name: sha256_file(p) for p in folder.iterdir()
                 if p.suffix in ('.joblib', '.safetensors', '.json', '.model', '.txt') and p.name != 'manifest.json'}
    save_json(folder / 'manifest.json', {'version': version,
              'backend': 'sklearn' if name == 'svm' else 'transformer', 'artifacts': artifacts,
              'tasks': {'sentiment': info}, 'youtube_validated': False})
    os.replace(folder, settings.model_dir / version)
    save_json(settings.model_dir / (name + '-result.json'), info)


def supervise(name, settings):
    command = [sys.executable, '-m', 'reviewai.prepare', '--stage', name]
    peak, start = 0, time.monotonic()
    budget = int(os.getenv('RIA_MEMORY_LIMIT_MB', '4200')) * 1024**2
    timeout = int(os.getenv('RIA_PREPARE_TIMEOUT_HOURS', '8')) * 3600
    heat = temperature()
    if heat is not None and heat >= 75:
        raise RuntimeError('Подготовка отложена: температура 75 °C или выше.')
    if psutil.virtual_memory().available < 1200 * 1024**2:
        raise RuntimeError('Подготовка отложена: меньше 1200 MiB свободной RAM.')
    temporary = (settings.model_dir / ('.preparing-' + name)).resolve()
    if temporary.parent != settings.model_dir.resolve() or name not in NAMES:
        raise RuntimeError('Некорректный путь временных весов.')
    if temporary.exists():
        shutil.rmtree(temporary)
    child_env = dict(os.environ, RIA_DATA_DIR=str(settings.data_dir), RIA_MODEL_DIR=str(settings.model_dir))
    with (settings.data_dir / 'preparation.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, env=child_env)
        try:
            while process.poll() is None:
                time.sleep(1)
                try:
                    rss = psutil.Process(process.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    continue
                peak = max(peak, rss)
                heat = temperature()
                if rss > budget or psutil.virtual_memory().available < 600 * 1024**2:
                    raise RuntimeError('Остановлено: достигнут лимит RAM.')
                if heat is not None and heat >= 75:
                    raise RuntimeError('Остановлено: датчик температуры достиг 75 °C.')
                if time.monotonic() - start > timeout:
                    raise RuntimeError('Остановлено: превышено время подготовки.')
            if process.returncode:
                raise RuntimeError('Подготовка не завершена; подробности в серверном data/preparation.log.')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if temporary.exists():
                shutil.rmtree(temporary)
    path = settings.model_dir / (name + '-result.json')
    result = json.loads(path.read_text(encoding='utf-8'))
    result['peak_rss_mb'] = round(peak / 1024**2, 1)
    save_json(path, result)
    return result


def ensure_models(retry=False):
    settings = Settings()
    if os.getenv('RIA_AUTO_PREPARE', 'false').lower() != 'true':
        return
    with preparation_lock(settings.model_dir):
        prepare_all(settings, retry)


def artifact_ready(settings, record):
    if not record or record.get('status') != 'ready':
        return False
    folder = (settings.model_dir / record['folder']).resolve()
    if folder.parent != settings.model_dir.resolve():
        return False
    try:
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        return bool(manifest['artifacts']) and all(
            (folder / name).resolve().parent == folder and
            sha256_file(folder / name) == digest
            for name, digest in manifest['artifacts'].items())
    except (OSError, ValueError, KeyError):
        return False


def prepare_all(settings, retry):
    path = settings.model_dir / 'comparison.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'models': []}
    records = {r['id']: r for r in previous['models']}
    report = {'models': [], 'selected': None, 'note': 'Выбор по validation Macro F1; test — независимая оценка. YouTube и смешанная речь отдельно не проверены.'}
    for name in NAMES:
        record = records.get(name)
        # Если процесс остановлен между сохранением этапа и общей таблицей, не обучаем заново.
        result_path = settings.model_dir / (name + '-result.json')
        if record is None and result_path.exists():
            record = json.loads(result_path.read_text(encoding='utf-8'))
        complete = artifact_ready(settings, record)
        if not complete and (not record or retry or record['status'] == 'ready'):
            print('Preparing', NAMES[name], flush=True)
            try:
                record = supervise(name, settings)
            except RuntimeError as exc:
                record = {'id': name, 'name': NAMES[name], 'status': 'unavailable', 'reason': str(exc)}
        report['models'].append(record)
        ready = [r for r in report['models'] if r['status'] == 'ready']
        # Несовпадающие выборки не сравниваем как один эксперимент.
        if ready:
            fingerprint = ready[0]['dataset_hash']
            ready = [r for r in ready if r['dataset_hash'] == fingerprint]
            winner = max(ready, key=lambda r: r['validation']['macro_f1'])
            report['selected'] = winner['id']
            temporary = settings.model_dir / 'active.tmp'
            temporary.write_text(winner['folder'], encoding='utf-8')
            os.replace(temporary, settings.model_dir / 'active.txt')
        save_json(path, report)


if __name__ == '__main__':
    from run import load_env
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=list(NAMES))
    parser.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=int(os.getenv('RIA_CPU_THREADS', '3'))):
        if args.stage:
            stage(args.stage, Settings())
        else:
            settings = Settings()
            with preparation_lock(settings.model_dir):
                prepare_all(settings, args.retry)
