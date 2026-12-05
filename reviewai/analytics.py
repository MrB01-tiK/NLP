import heapq
import json
from collections import Counter, defaultdict

from .nlp import LABELS


def summarize(db, object_id):
    sentiments, languages, emotions, keywords, topics = Counter(), Counter(), Counter(), Counter(), Counter()
    actual, predicted, activity, aspects = Counter(), Counter(), {}, {}
    top_positive, top_negative, top_likes, questions = [], [], [], []
    total = processed = confident = toxicity_count = 0
    confidence_sum = toxicity_sum = rating_sum = prediction_sum = 0
    versions = Counter()
    with db.connect() as c:
        for raw in c.execute('SELECT * FROM reviews WHERE object_id=? ORDER BY id', (object_id,)):
            r = dict(raw)
            total += 1
            if r['rating'] is not None:
                actual[str(r['rating'])] += 1
                rating_sum += r['rating']
            if not r['analysis']:
                continue
            a = json.loads(r['analysis'])
            processed += 1
            sentiments[a['sentiment']] += 1
            languages[a['language']] += 1
            emotions[a['emotion']] += 1
            keywords.update(set(a['keywords']))
            topics[a['topic']] += 1
            versions[a['model_version']] += 1
            if a['confidence'] is not None:
                confidence_sum += a['confidence']
                confident += 1
            if a['toxicity'] is not None:
                toxicity_sum += a['toxicity']
                toxicity_count += 1
            if a['predicted_rating'] is not None:
                predicted[str(a['predicted_rating'])] += 1
                prediction_sum += a['predicted_rating']
            evidence = {'id': r['id'], 'text': r['text'][:1000], 'likes': r['likes'], 'sentiment': a['sentiment'], 'confidence': a['confidence']}
            for bucket, eligible, score in [(top_positive, a['sentiment'] in ('positive', 'very_positive'), a['confidence'] or 0),
                                             (top_negative, a['sentiment'] in ('negative', 'very_negative'), a['confidence'] or 0),
                                             (top_likes, True, r['likes'])]:
                if eligible:
                    heapq.heappush(bucket, (score, r['id'], evidence))
                    if len(bucket) > 10:
                        heapq.heappop(bucket)
            if 'question' in a['signals'] and len(questions) < 10:
                questions.append(evidence)
            date = (r['published'] or '')[:10]
            if date:
                day = activity.setdefault(date, {'count': 0, 'positive': 0, 'negative': 0, 'uncertain': 0})
                day['count'] += 1
                for key in ('positive', 'negative', 'uncertain'):
                    day[key] += int(key in a['sentiment'])
            # One review contributes at most once to each aspect/polarity count.
            seen = set()
            for item in a['aspects']:
                pair = (item['name'], item['sentiment'])
                if pair in seen:
                    continue
                seen.add(pair)
                aspect = aspects.setdefault(item['name'], {'counts': Counter(), 'evidence': []})
                aspect['counts'][item['sentiment']] += 1
                if len(aspect['evidence']) < 4:
                    aspect['evidence'].append({'review_id': r['id'], 'text': item['evidence'], 'sentiment': item['sentiment']})
    last = db.one('SELECT collection FROM jobs WHERE object_id=? ORDER BY created DESC LIMIT 1', (object_id,))
    return {'total': total, 'processed': processed, 'sentiments': {k: sentiments[k] for k in LABELS},
            'percentages': {k: round(sentiments[k] * 100 / processed, 2) if processed else 0 for k in LABELS},
            'languages': dict(languages), 'emotions': dict(emotions), 'keywords': dict(keywords.most_common(35)), 'topics': dict(topics.most_common(15)),
            'actual_ratings': dict(actual), 'predicted_ratings': dict(predicted),
            'actual_rating_count': sum(actual.values()), 'predicted_rating_count': sum(predicted.values()),
            'average_actual_rating': rating_sum / sum(actual.values()) if actual else None,
            'average_predicted_rating': prediction_sum / sum(predicted.values()) if predicted else None,
            'mean_confidence': confidence_sum / confident if confident else None, 'confidence_count': confident,
            'mean_toxicity': toxicity_sum / toxicity_count if toxicity_count else None, 'toxicity_evaluated': toxicity_count,
            'aspects': aspects, 'activity': dict(sorted(activity.items())),
            'top_positive': [r[2] for r in sorted(top_positive, reverse=True)], 'top_negative': [r[2] for r in sorted(top_negative, reverse=True)],
            'top_likes': [r[2] for r in sorted(top_likes, reverse=True)], 'questions': questions,
            'model_versions': dict(versions), 'collection': json.loads(last['collection']) if last else {},
            'notes': ['Выводы относятся только к полученной выборке.', 'Аспекты и признаки намерения экспериментальны.',
                      'Токсичность оценивается только при наличии модели для языка. Перенос TextDetox на отзывы/YouTube не проверен.', 'Эмоции обучены на английских Reddit-комментариях; перенос на другой домен не проверен.']}
