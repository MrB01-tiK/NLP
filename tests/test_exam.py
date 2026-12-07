"""Проверки экзаменационного split и очистки без загрузки нейросетей."""
import pytest

pytest.importorskip('pandas')
from reviewai.exam import clean, words, perturb, load_data, DATA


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
