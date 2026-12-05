"""Optional, separately versioned RU/EN toxicity model; never changes sentiment labels."""
import hashlib
import json
import os
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from .datasets import download
from .training import split_rows, train_task


def run():
    import pyarrow.parquet as pq
    directory = Path('data/training')
    directory.mkdir(parents=True, exist_ok=True)
    provenance, rows = [], []
    for language in ('ru', 'en'):
        name = language + '-00000-of-00001.parquet'
        path = directory / ('toxicity-' + name)
        download('https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset/resolve/main/data/' + name, path, provenance)
        for row in pq.read_table(path).to_pylist():
            if row['toxic'] not in (0, 1):
                raise ValueError('Unknown toxicity label')
            rows.append({'text': row['text'], 'label': str(row['toxic']), 'language': language, 'split': ''})
    version = 'toxicity-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    folder = Path('models') / version
    folder.mkdir(parents=True, exist_ok=False)
    result = train_task(split_rows(rows), 'toxicity', folder)
    source = {'url': 'https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset', 'license': 'OpenRAIL++ (dataset card)',
              'languages': ['ru', 'en'], 'limits': 'TextDetox 2024/2025 compilation, 5000 texts per language. Source domains differ from product reviews and YouTube; no Kazakh. See original corpus credits and use restrictions in dataset card.'}
    manifest = {'version': version, 'task': result, 'source': source, 'downloads': provenance,
                'sha256': hashlib.sha256((folder / 'toxicity.joblib').read_bytes()).hexdigest()}
    (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    temp = Path('models/toxicity.tmp')
    temp.write_text(version, encoding='utf-8')
    os.replace(temp, Path('models/toxicity.txt'))
    print(json.dumps({'version': version, 'test_macro_f1': result['test']['macro_f1']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        run()
