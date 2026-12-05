"""Explicit, reproducible training; no training in HTTP requests or pseudo labels."""
import argparse
import csv
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import psutil
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


def normalized(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def split_rows(rows):
    # Remove conflicting labels entirely, and keep official test > validation > train
    # for duplicates so none of their normalized text reaches a training fold.
    groups = {}
    for row in rows:
        text = row['text'].strip()
        key = normalized(text)
        if len(key) < 3 or len(text) > 10000:
            continue
        groups.setdefault(key, []).append(row)
    clean = []
    rank = {'test': 3, 'validation': 2, 'train': 1, '': 0}
    for group in groups.values():
        if len({(r['label'], r.get('rating')) for r in group}) != 1:
            continue
        clean.append(max(group, key=lambda r: rank[r.get('split', '')]))
    splits = {s: [r for r in clean if r.get('split') == s] for s in ['train', 'validation', 'test']}
    unsplit = [r for r in clean if not r.get('split')]
    if unsplit:
        strat = [r['language'] + ':' + str(r['label']) for r in unsplit]
        train, rest = train_test_split(unsplit, test_size=.3, stratify=strat, random_state=42)
        val, test = train_test_split(rest, test_size=.5, stratify=[r['language'] + ':' + str(r['label']) for r in rest], random_state=42)
        for key, subset in zip(splits, [train, val, test]):
            splits[key].extend(subset)
    keys = {s: {normalized(r['text']) for r in rs} for s, rs in splits.items()}
    assert not (keys['train'] & keys['test'] or keys['train'] & keys['validation'] or keys['test'] & keys['validation'])
    if any(not rs for rs in splits.values()):
        raise ValueError('All three splits must contain labeled examples')
    return splits


def make_model(architecture, c=1):
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), max_features=40000, min_df=2, sublinear_tf=True, dtype=np.float32)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=60000, min_df=2, sublinear_tf=True, dtype=np.float32)),
    ])
    classifier = (LogisticRegression(C=c, max_iter=350, class_weight='balanced', solver='liblinear') if architecture == 'logistic'
                  else CalibratedClassifierCV(LinearSVC(C=c, class_weight='balanced', random_state=42), cv=3))
    return Pipeline([('features', features), ('classifier', classifier)])


def metrics(model, rows):
    x, y = [r['text'] for r in rows], [str(r['label']) for r in rows]
    start = time.perf_counter()
    pred = model.predict(x)
    seconds = time.perf_counter() - start
    labels = sorted(set(y) | set(pred))
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    per_language = {}
    for lang in sorted({r['language'] for r in rows}):
        indexes = [i for i, r in enumerate(rows) if r['language'] == lang]
        actual, predicted = np.array(y)[indexes], np.array(pred)[indexes]
        language_report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
        per_language[lang] = {'n': len(indexes), 'accuracy': accuracy_score(actual, predicted),
                              'macro_f1': language_report['macro avg']['f1-score'],
                              'precision': language_report['macro avg']['precision'],
                              'recall': language_report['macro avg']['recall'],
                              'labels': labels, 'confusion_matrix': confusion_matrix(actual, predicted, labels=labels).tolist(),
                              'support': dict(Counter(actual))}
    return {'n': len(rows), 'accuracy': accuracy_score(y, pred), 'macro_f1': report['macro avg']['f1-score'],
            'precision': report['macro avg']['precision'], 'recall': report['macro avg']['recall'],
            'weighted_f1': report['weighted avg']['f1-score'], 'classification_report': report,
            'labels': labels, 'confusion_matrix': confusion_matrix(y, pred, labels=labels).tolist(),
            'seconds': seconds, 'texts_per_second': len(rows) / max(seconds, 1e-9),
            'rss_mb': psutil.Process().memory_info().rss / 1024**2, 'per_language': per_language}


def train_task(splits, name, output, architectures=('logistic', 'svm')):
    results, best, best_score = [], None, -1
    for architecture in architectures:
        for c in (.5, 2):
            start = time.perf_counter()
            model = make_model(architecture, c)
            model.fit([r['text'] for r in splits['train']], [str(r['label']) for r in splits['train']])
            validation = metrics(model, splits['validation'])
            result = {'architecture': architecture, 'C': c, 'training_seconds': time.perf_counter() - start, 'validation': validation}
            results.append(result)
            print(json.dumps({'task': name, 'architecture': architecture, 'C': c, 'validation_macro_f1': validation['macro_f1']}), flush=True)
            if validation['macro_f1'] > best_score:
                best, best_score, winner = model, validation['macro_f1'], result.copy()
    # Selection is locked before touching the test set. Test is run once on the selected model.
    winner['test'] = metrics(best, splits['test'])
    winner['candidates'] = results
    winner['splits'] = {s: {'n': len(rs), 'classes': dict(Counter(str(r['label']) for r in rs)),
                             'text_hash': hashlib.sha256('\n'.join(sorted(normalized(r['text']) for r in rs)).encode()).hexdigest()}
                        for s, rs in splits.items()}
    winner['languages'] = sorted({r['language'] for r in splits['train']})
    winner['classes'] = list(best.classes_)
    joblib.dump(best, output / (name + '.joblib'), compress=3)
    return winner


def train(directory, model_dir):
    with (directory / 'reviews.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if any(r['label'] not in ('positive', 'negative', 'neutral') for r in rows):
        raise ValueError('Unexpected sentiment labels; regenerate data with reviewai.datasets')
    splits = split_rows(rows)
    version = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    output = model_dir / version
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'version': version, 'created': time.time(), 'tasks': {}, 'youtube_validated': False,
                'language_detection': 'heuristic; mixed-language accuracy not measured',
                'limitations': ['Reviews test sets do not validate YouTube sentiment.', 'English review data is binary; neutral is not validated.',
                                'Kazakh ratings are trained on undersampled app/book/map/market reviews.',
                                'Mixed language, irony, sarcasm and toxicity have no validated classifier.',
                                'Aspect extraction and intent flags are experimental rules, not evaluated ABSA.'],
                'sources': json.loads((directory / 'provenance.json').read_text(encoding='utf-8'))}
    manifest['tasks']['sentiment'] = train_task(splits, 'sentiment', output)
    rating_splits = {s: [dict(r, label=str(r['rating'])) for r in rs if r.get('rating') is not None] for s, rs in splits.items()}
    manifest['tasks']['rating'] = train_task(rating_splits, 'rating', output)
    # Separate English social-comment sentiment. Retain Google's official splits.
    emotions = (directory / 'go_emotions.txt').read_text(encoding='utf-8').splitlines()
    mapping = json.loads((directory / 'go_sentiment_mapping.json').read_text(encoding='utf-8'))
    sentiment_by_emotion = {emotion: sentiment for sentiment, values in mapping.items() for emotion in values}
    comment_rows, emotion_rows = [], []
    wanted = {'joy', 'anger', 'sadness', 'surprise', 'disappointment', 'admiration', 'fear', 'neutral'}
    for file, split in [('train', 'train'), ('dev', 'validation'), ('test', 'test')]:
        with (directory / f'go_{file}.tsv').open(encoding='utf-8', newline='') as f:
            for text, labels, _ in csv.reader(f, delimiter='\t'):
                names = [emotions[int(i)] for i in labels.split(',')]
                sentiments = {sentiment_by_emotion.get(e, 'neutral') for e in names}
                if len(sentiments) == 1 and 'ambiguous' not in sentiments:
                    comment_rows.append({'text': text, 'label': next(iter(sentiments)), 'language': 'en', 'split': split})
                if len(names) == 1 and names[0] in wanted:
                    emotion_rows.append({'text': text, 'label': names[0], 'language': 'en', 'split': split})
    manifest['tasks']['comments'] = train_task(split_rows(comment_rows), 'comments', output, ('logistic',))
    manifest['tasks']['emotion'] = train_task(split_rows(emotion_rows), 'emotion', output, ('logistic',))
    manifest['artifacts'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*.joblib')}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    # Atomic pointer: a running deployment reloads only after explicit restart/reload.
    temp = model_dir / 'active.tmp'
    temp.write_text(version, encoding='utf-8')
    os.replace(temp, model_dir / 'active.txt')
    print(json.dumps({'active_version': version, 'test': {k: v['test']['macro_f1'] for k, v in manifest['tasks'].items()}}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data/training'))
    p.add_argument('--models', type=Path, default=Path('models'))
    args = p.parse_args()
    with threadpool_limits(limits=int(os.getenv('RIA_CPU_THREADS', '3'))):
        train(args.data, args.models)
