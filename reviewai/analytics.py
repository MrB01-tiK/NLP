import heapq
import json
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .nlp import LABELS, STOP


def summarize(db, object_id):
    sentiments, languages, versions = Counter(), Counter(), Counter()
    aspects, texts, top_positive, top_negative = {}, [], [], []
    total = processed = 0
    with db.connect() as c:
        for row in c.execute('SELECT id,text,likes,analysis,model_version FROM reviews WHERE object_id=? ORDER BY id', (object_id,)):
            total += 1
            if not row['analysis']:
                continue
            a = json.loads(row['analysis'])
            # Совместимость с прежними результатами без удаления данных.
            label = {'very_positive': 'positive', 'very_negative': 'negative', 'mixed': 'uncertain'}.get(a['sentiment'], a['sentiment'])
            label = label if label in LABELS else 'uncertain'
            processed += 1
            sentiments[label] += 1
            languages[a['language']] += 1
            versions[row['model_version']] += 1
            if len(texts) < 5000:
                texts.append(row['text'])
            evidence = {'id': row['id'], 'text': row['text'][:1500], 'confidence': a.get('confidence'), 'likes': row['likes']}
            bucket = top_positive if label == 'positive' else top_negative if label == 'negative' else None
            if bucket is not None:
                heapq.heappush(bucket, (a.get('confidence') or 0, row['id'], evidence))
                if len(bucket) > 10:
                    heapq.heappop(bucket)
            seen = set()
            for item in a.get('aspects', []):
                pair = (item['name'], item['sentiment'])
                if pair in seen:
                    continue
                seen.add(pair)
                aspect = aspects.setdefault(item['name'], {'counts': Counter(), 'evidence': []})
                aspect['counts'][item['sentiment']] += 1
                if len(aspect['evidence']) < 4:
                    aspect['evidence'].append({'review_id': row['id'], 'text': item['evidence'], 'sentiment': item['sentiment']})
    keywords = {}
    if texts:
        try:
            vectorizer = TfidfVectorizer(stop_words=sorted(STOP), max_features=3000, ngram_range=(1, 2))
            matrix = vectorizer.fit_transform(texts)
            weights = np.asarray(matrix.mean(axis=0)).ravel()
            words = vectorizer.get_feature_names_out()
            keywords = {words[i]: round(float(weights[i]), 5) for i in weights.argsort()[-15:][::-1] if weights[i] > 0}
        except ValueError:
            pass
    last = db.one('SELECT collection FROM jobs WHERE object_id=? ORDER BY created DESC LIMIT 1', (object_id,))
    percentages = {k: round(sentiments[k] * 100 / processed, 2) if processed else 0 for k in LABELS}
    summary = (f"Обработано {processed} из {total} сохранённых текстов: положительных {sentiments['positive']}, "
               f"нейтральных {sentiments['neutral']}, отрицательных {sentiments['negative']}, неопределённых {sentiments['uncertain']}.")
    return {'total': total, 'processed': processed, 'sentiments': {k: sentiments[k] for k in LABELS},
            'percentages': percentages, 'languages': dict(languages), 'keywords': keywords,
            'keywords_sample': len(texts), 'aspects': aspects,
            'topics': {name: sum(item['counts'].values()) for name, item in aspects.items()},
            'top_positive': [r[2] for r in sorted(top_positive, reverse=True)],
            'top_negative': [r[2] for r in sorted(top_negative, reverse=True)],
            'model_versions': dict(versions), 'collection': json.loads(last['collection']) if last else {},
            'summary': summary if processed else 'Обработанных текстов пока нет.',
            'notes': ['Выводы относятся только к полученной выборке; это оценки модели.',
                      'Темы и оценки отдельных фраз извлечены автоматически и могут ошибаться.',
                      'Язык определяется простыми правилами. Качество на смешанной речи и YouTube отдельно не измерено.']}
