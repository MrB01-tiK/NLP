import pytest

from reviewai.sources import parse_import


def test_csv_limit_stops_without_reading_whole_file():
    body = 'text\n' + ''.join(f'отзыв {i}\n' for i in range(50))
    with pytest.raises(ValueError, match='Не более 10 строк'):
        parse_import(body.encode('utf-8'), 'reviews.csv', 10)


def test_txt_within_limit_is_accepted():
    rows, info = parse_import('первый отзыв\nвторой отзыв\n'.encode('utf-8'), 'reviews.txt', 10)
    assert [r['text'] for r in rows] == ['первый отзыв', 'второй отзыв']
    assert info['received'] == 2


def test_deeply_nested_json_is_a_validation_error():
    payload = ('[' * 200000 + ']' * 200000).encode('utf-8')
    with pytest.raises(ValueError, match='слишком глубоко'):
        parse_import(payload, 'reviews.json', 10)


def test_empty_csv_reports_no_texts():
    with pytest.raises(ValueError, match='нет непустых текстов'):
        parse_import('text\n\n'.encode('utf-8'), 'reviews.csv', 10)
