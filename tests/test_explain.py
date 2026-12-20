"""Explanations: additivity against the SVM fold, chunk positions, term aggregation, verdict and /api/explain."""
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from reviewai.explain import Explainer, aggregate_terms, verdict

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / 'fixtures'
MODEL = ROOT / 'models' / 'active.txt'

needs_model = pytest.mark.skipif(not MODEL.exists(), reason='Train real models first')

SAMPLE = [
    'Отличный товар, доставили быстро, качество на высоте. Очень довольна покупкой.',
    'Ужасное качество, сломалось через неделю. Деньги на ветер, не рекомендую.',
    'Очень-очень плохо, но доставка была быстрой и курьер вежливый 😊',
    'Супер! Пользуюсь уже месяц, всё работает идеально, спасибо магазину.',
    'Нормальный товар за свои деньги, ничего особенного.',
]


@pytest.fixture(scope='module')
def pipeline():
    if not MODEL.exists():
        pytest.skip('Train real models first')
    version = MODEL.read_text(encoding='utf-8').strip()
    return joblib.load(ROOT / 'models' / version / 'sentiment.joblib')


@pytest.mark.parametrize('fold', [0, 1, 2])
@needs_model
def test_contributions_plus_intercept_equal_fold_decision(pipeline, fold):
    explainer = Explainer(pipeline, fold=fold)
    estimator = explainer.folds[0]
    weights = explainer.polarity_vector()
    # Full linear score of the same fold, computed from the pipeline's own features.
    x = np.hstack([explainer.word.transform(SAMPLE).toarray(), explainer.char.transform(SAMPLE).toarray()])
    score = x @ (estimator.coef_[explainer.pos] - estimator.coef_[explainer.neg]) + (
        estimator.intercept_[explainer.pos] - estimator.intercept_[explainer.neg])
    polarity_weights = estimator.coef_[explainer.pos] - estimator.coef_[explainer.neg]
    for text, expected in zip(SAMPLE, score):
        _, results, _ = explainer.attribute(text, [polarity_weights])
        assert sum(results[0]) + (estimator.intercept_[explainer.pos] - estimator.intercept_[explainer.neg]) == pytest.approx(expected, abs=1e-9)


@needs_model
def test_chunk_spans_are_inside_text_and_cover_only_real_words(pipeline):
    explainer = Explainer(pipeline)
    for text in SAMPLE:
        result = explainer.explain(text, 'positive')
        for span in result['chunks']:
            assert 0 <= span['start'] < span['end'] <= len(text)
            assert text[span['start']:span['end']].strip() == text[span['start']:span['end']]


@needs_model
def test_word_contributions_are_reported_for_known_words(pipeline):
    explainer = Explainer(pipeline)
    result = explainer.explain('Отличный товар, отличное качество, спасибо', 'positive')
    assert result['words'] and all(w['term'] for w in result['words'])
    assert result['predicted'] == 'positive'


def test_aggregate_terms_drops_rare_terms_and_sorts_by_contribution():
    names = np.array(['отлично', 'ужасно', 'редкое', 'доставка', 'ужасная'], dtype=object)
    scores = np.array([2.0, -3.0, 9.0, 0.5, -1.0])
    docs = np.array([5, 4, 1, 3, 3])
    result = aggregate_terms(names, scores, docs, min_docs=3, top=10)
    assert [t['term'] for t in result['positive']] == ['отлично', 'доставка']
    assert [t['term'] for t in result['negative']] == ['ужасно', 'ужасная']
    assert all(t['docs'] >= 3 for t in result['positive'] + result['negative'])
    assert 'редкое' not in {t['term'] for t in result['positive']}


@needs_model
def test_term_aggregation_on_fixture_reviews(pipeline):
    texts = json.loads((FIXTURES / 'terms_reviews.json').read_text(encoding='utf-8'))
    result = Explainer(pipeline).term_scores(texts, min_docs=3, top=10)
    assert result['positive'] and result['negative']
    assert all(t['score'] > 0 and t['docs'] >= 3 for t in result['positive'])
    assert all(t['score'] < 0 and t['docs'] >= 3 for t in result['negative'])
    assert all(len(v) <= 10 for v in result.values())
    assert all('kind' in t for t in result['positive'] + result['negative'])


def stats(pos, neg, neu=0, unc=0):
    total = pos + neg + neu + unc
    share = (lambda n: 100 * n / total) if total else (lambda n: 0.0)
    return {'processed': total, 'percentages': {'positive': share(pos), 'negative': share(neg),
                                                  'neutral': share(neu), 'uncertain': share(unc)}}


def test_verdict_templates():
    assert verdict(stats(60, 10, 30)).startswith('В целом положительно: 60%')
    assert verdict(stats(5, 70, 25)).startswith('В целом отрицательно: 70%')
    assert verdict(stats(45, 45, 10)).startswith('Мнения разделились')
    assert verdict(stats(40, 20, 40)).startswith('Смешанная картина')
    assert verdict(stats(0, 0)) is None


def test_verdict_names_top_words_and_flags_small_samples():
    terms = {'positive': [{'term': 'доставка'}, {'term': 'качество'}], 'negative': [{'term': 'сервис'}]}
    text = verdict(stats(60, 10, 30), terms)
    assert 'Чаще хвалят «доставка и качество»' in text and 'Чаще критикуют «сервис»' in text
    small = verdict(stats(3, 0, 0))
    assert small.startswith('Выборка мала, вывод предварительный.')


@pytest.fixture
def api(tmp_path):
    if not MODEL.exists():
        pytest.skip('Train real models first for end-to-end tests')
    from fastapi.testclient import TestClient
    from reviewai.app import create_app
    from reviewai.config import Settings
    settings = Settings(data_dir=tmp_path / 'runtime', model_dir=ROOT / 'models',
                        token='test-only-token-not-a-secret-32-characters', secure_cookie=False)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        yield client


@needs_model
def test_explain_response_format(api):
    response = api.post('/api/explain', json={'text': 'Отличный товар, спасибо'})
    assert response.status_code == 200
    body = response.json()
    for key in ('sentiment', 'confidence', 'probabilities', 'predicted', 'chunks', 'words', 'intercept', 'model_version'):
        assert key in body
    assert set(body['probabilities']) == {'negative', 'neutral', 'positive'}
    assert 0 <= body['confidence'] <= 1


@needs_model
def test_explain_length_limit_and_empty_text(api):
    assert api.post('/api/explain', json={'text': 'а' * 1000}).status_code == 200
    assert api.post('/api/explain', json={'text': 'а' * 1001}).status_code == 422
    assert api.post('/api/explain', json={'text': '   '}).status_code == 422
    assert api.post('/api/explain', json={'text': ''}).status_code == 422


@needs_model
def test_explain_is_rate_limited_per_owner(api):
    statuses = [api.post('/api/explain', json={'text': 'проверка лимита'}).status_code for _ in range(21)]
    assert statuses[:20] == [200] * 20
    assert statuses[20] == 429


@needs_model
def test_terms_and_explained_reviews_for_an_object(api):
    import hashlib
    import time
    api.get('/healthz')  # sets the visitor cookie
    owner = hashlib.sha256(api.cookies.get('ria_visitor', '').encode()).hexdigest()
    texts = json.loads((FIXTURES / 'terms_reviews.json').read_text(encoding='utf-8'))
    app = api.app
    now = time.time()
    app.state.db.execute('INSERT INTO objects(id,source,title,kind,created,updated,owner_id) VALUES(?,?,?,?,?,?,?)',
                         ('terms-object', 'import', 'Фикстура', 'review', now, now, owner))
    version = app.state.analyzer.version
    analyses = app.state.analyzer.analyze(texts, 'review')
    for i, (text, analysis) in enumerate(zip(texts, analyses)):
        app.state.db.execute("INSERT INTO reviews(object_id,external_id,text,text_hash,author,rating,likes,published,fetched,analysis,model_version) "
                             "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                             ('terms-object', f'r{i}', text, f'h{i}', '', None, 0, None, now, json.dumps(analysis, ensure_ascii=False), version))
    terms = api.get('/api/objects/terms-object/terms')
    assert terms.status_code == 200
    assert set(terms.json()) == {'positive', 'negative'}
    listing = api.get('/api/objects/terms-object/reviews?explain=1&limit=3')
    assert listing.status_code == 200
    first = listing.json()['items'][0]
    assert first['explanation']['current_model'] is True
    assert {'chunks', 'words', 'predicted'} <= set(first['explanation'])
    detail = api.get('/api/objects/terms-object').json()
    assert detail['verdict'] and 'Выборка мала' in detail['verdict']


def test_steam_title_hint_from_slug():
    from reviewai.adapters import identify
    detected = identify('https://store.steampowered.com/app/730/Counter-Strike_2/')
    assert detected['identifier'] == '730' and detected['title_hint'] == 'Counter Strike 2'
    assert identify('https://store.steampowered.com/app/570/')['title_hint'] is None
