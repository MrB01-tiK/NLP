"""Проверки split, очистки и сервера с реальными экзаменационными весами."""
import pytest

pytest.importorskip('pandas')
from reviewai.exam import clean, words, perturb, load_data, DATA, MODELS, OUT


def test_contacts_and_negation():
    text = clean('Не понравилось! mail@example.com https://example.com +7 (777) 123-45-67 @user')
    assert words(text) == ['не', 'понравилось']
    assert perturb('хороший товар', 'typos') != 'хороший товар'


@pytest.mark.skipif(not (DATA / 'reviews.jsonl').exists(), reason='Run exam --stage data first')
def test_fixed_exam_split():
    splits = load_data()
    assert {k:len(v) for k,v in splits.items()} == {'train':2100, 'validation':450, 'test':450}
    ids = [set(f.id) for f in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for frame in splits.values():
        assert set(frame.source) == {'rureviews'}
        assert frame.label.value_counts().nunique() == 1
        assert frame.word_count.mean() >= 15


@pytest.mark.skipif(not (MODELS/'active.txt').exists(), reason='Run exam evaluation first')
def test_exam_server_loads_saved_transformer(tmp_path):
    import pandas as pd
    from fastapi.testclient import TestClient
    from reviewai.app import create_app
    from reviewai.config import Settings
    app = create_app(Settings(data_dir=tmp_path, model_dir=MODELS, secure_cookie=False), start_worker=False)
    with TestClient(app) as client:
        assert client.get('/healthz').status_code == 200
        assert client.get('/').status_code == 200
        assert client.get('/api/status').status_code == 401
        report = client.get('/api/models').json()
        assert report['selected'] == 'transformer' and len(report['models']) == 3
        model = app.state.analyzer.models['sentiment']
        texts = load_data()['test'].text.head(12).tolist()
        stored = pd.read_csv(OUT/'transformer_test_predictions.csv').prediction.head(12).tolist()
        assert model.predict(texts).tolist() == stored
