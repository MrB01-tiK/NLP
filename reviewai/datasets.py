"""Download only the corpora actually used; record provenance and content hashes."""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    'rureviews': {'url': 'https://github.com/sismetanin/rureviews', 'license': 'Apache-2.0',
                  'languages': ['ru'], 'limits': 'Clothing reviews; labels derived from ratings.'},
    'uci': {'url': 'https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences', 'license': 'CC-BY-4.0',
            'languages': ['en'], 'limits': 'Amazon/Yelp only (2000 sentences); IMDB excluded. Binary labels, no neutral class. Kotzias et al., 2015.'},
    'kazsandra': {'url': 'https://github.com/IS2AI/KazSAnDRA', 'license': 'CC-BY-4.0',
                  'languages': ['kk'], 'limits': 'Rating-derived labels, code switching, undersampled training. Yeshpanov & Varol, 2024.'},
    'goemotions': {'url': 'https://github.com/google-research/google-research/tree/master/goemotions', 'license': 'Apache-2.0',
                   'languages': ['en'], 'limits': 'Reddit domain, not a YouTube validation set. Demszky et al., 2020.'},
    'marc': {'url': 'https://registry.opendata.aws/amazon-reviews-ml/', 'status': 'not_downloaded',
             'limits': 'Official hosting discontinued. No Russian or Kazakh in original corpus.'},
}


def download(url, path, provenance):
    if not path.exists():
        req = urllib.request.Request(url, headers={'User-Agent': 'ReviewIntelligence/1.0 (dataset research)'})
        with urllib.request.urlopen(req, timeout=90) as response:
            content = response.read(100 * 1024 * 1024 + 1)
        if len(content) > 100 * 1024 * 1024:
            raise ValueError('Dataset download exceeds 100 MiB')
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_bytes(content)
        os.replace(temporary, path)
    content = path.read_bytes()
    provenance.append({'file': path.name, 'url': url, 'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)})
    return content


def prepare(directory, ru_limit=18000):
    directory.mkdir(parents=True, exist_ok=True)
    provenance, rows = [], []
    raw = download('https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv', directory / 'rureviews.tsv', provenance)
    ru = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t'))
    random.Random(42).shuffle(ru)
    counts = {}
    for r in ru:
        # The upstream corpus spells the neutral class "neautral".
        label = {'neautral': 'neutral'}.get(r['sentiment'], r['sentiment'])
        if label not in ('negative', 'neutral', 'positive'):
            raise ValueError('Unexpected RuReviews label: ' + label)
        if counts.get(label, 0) >= ru_limit // 3:
            continue
        counts[label] = counts.get(label, 0) + 1
        rows.append({'text': r['review'], 'label': label, 'language': 'ru', 'source': 'rureviews', 'split': '', 'rating': None})
    raw = download('https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip', directory / 'uci.zip', provenance)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            # IMDB is forbidden in the final exam, including the UCI subset.
            if name.endswith('_labelled.txt') and '__MACOSX' not in name and 'imdb' not in name.lower():
                for line in z.read(name).decode('utf-8-sig').split('\n'):
                    if not line.strip():
                        continue
                    text, label = line.rsplit('\t', 1)
                    rows.append({'text': text, 'label': 'positive' if label.strip() == '1' else 'negative', 'language': 'en', 'source': 'uci', 'split': '', 'rating': None})
    for name, split in [('08_sc_train_rus', 'train'), ('09_sc_valid', 'validation'), ('10_sc_test', 'test')]:
        raw = download(f'https://raw.githubusercontent.com/IS2AI/KazSAnDRA/main/dataset/{name}.zip', directory / f'{name}.zip', provenance)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            data = z.read(name + '.csv').decode('utf-8-sig')
        for r in csv.DictReader(io.StringIO(data)):
            rating = int(r['label']) + 1
            rows.append({'text': r['text'], 'label': 'negative' if rating <= 2 else 'neutral' if rating == 3 else 'positive',
                         'language': 'kk', 'source': 'kazsandra', 'split': split, 'rating': rating})
    with (directory / 'reviews.jsonl.tmp').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(directory / 'reviews.jsonl.tmp', directory / 'reviews.jsonl')
    # Official emotion and sentiment mapping, preserved as separate tasks.
    prefix = 'https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/'
    for name in ['train.tsv', 'dev.tsv', 'test.tsv', 'emotions.txt', 'sentiment_mapping.json']:
        download(prefix + name, directory / ('go_' + name), provenance)
    (directory / 'provenance.json').write_text(json.dumps({'sources': SOURCES, 'downloads': provenance}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'review_rows': len(rows), 'sources': list(SOURCES), 'directory': str(directory)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--directory', type=Path, default=Path('data/training'))
    p.add_argument('--ru-limit', type=int, default=18000)
    args = p.parse_args()
    prepare(args.directory, args.ru_limit)
