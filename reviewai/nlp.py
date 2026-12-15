import copy
import hashlib
import json
import re
import time
from collections import Counter, OrderedDict

import joblib
from threadpoolctl import threadpool_limits

LABELS = ['positive', 'neutral', 'negative', 'uncertain']
ASPECTS = {
    'Качество': r'качеств|сборк|quality|сапа', 'Цена': r'цен[аыуе]|стоимост|дорог|дешев|price|cost|баға|қымбат|арзан',
    'Надёжность': r'надеж|надёж|слом|reliab|сенімді', 'Производительность': r'производительност|performance|жылдам',
    'Доставка': r'достав|курьер|deliver|shipping|жеткіз', 'Обслуживание': r'обслуж|сервис|продавец|service|қызмет',
    'Удобство': r'удоб|comfort|ыңғай', 'Долговечность': r'долговеч|износ|durab',
    'Внешний вид': r'дизайн|красив|выгляд|design|appearance|әдемі', 'Соответствие описанию': r'описани|description|сипаттама',
    'Сенсор': r'сенсор|sensor', 'Вес': r'\bвес\b|тяжел|тяжёл|weight|салмақ', 'Форма': r'форм[ауы]|shape',
    'Батарея': r'батаре|аккумулятор|автоном|battery|заряд', 'Колёсико': r'колесик|колёсик|scroll|wheel',
    'Кнопки': r'кноп|button|батырма', 'Задержка': r'задерж|latency|input lag',
    'Программное обеспечение': r'драйвер|приложени|software|driver|қосымша',
    'Экран': r'экран|screen|display', 'Камера': r'камер|camera', 'Нагрев': r'нагрев|греет|overheat|қызады',
    'Процессор': r'процессор|processor|\bcpu\b',
    'Звук': r'звук|микрофон|audio|sound|дыбыс',
    'Содержание': r'содержани|контент|тема ролика|content|мазмұн',
    'Монтаж': r'монтаж|editing|edit of|өңдеу',
    'Объяснение': r'объясн|понятно|explain|түсіндір',
}
STOP = set('это этот эта очень просто товар для как что все уже при так еще ещё был была были мне меня его она они оно или если тоже но нет есть на не и в с а по за от из у к о the a an and or is are was were be been to of for it this that with in on my i you we they but very just not'.split())
STOP.update('ты вы мы бы быт мб да тут там by here there me us no so мен сен ол бұл үшін бір және бар жоқ'.split())


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def language(text):
    lower = text.lower()
    kk = bool(re.search(r'[әғқңөұүһі]|\b(жаксы|керемет|рахмет|кушти|жаман|жоқ)\b', lower))
    ru = bool(re.search(r'[а-яё]', lower))
    en = len(re.findall(r'\b[a-z]{2,}\b', lower)) >= 2
    ru_words = bool(re.search(r'\b(это|очень|спасибо|товар|хороший|плохой|доставка|просто|для|что|но)\b', lower))
    if (kk and ru_words) or (en and ru):
        return 'mixed'
    if kk:
        return 'kk'
    if ru:
        return 'ru'
    if re.search(r'[a-zA-Z]', text):
        return 'en'
    return 'unknown'


def keywords(text):
    words = [w for w in re.findall(r'[^\W\d_]{3,}', text.lower()) if w not in STOP]
    return [w for w, _ in Counter(words).most_common(8)]


def signals(text):
    lower = text.lower()
    patterns = {
        'question': r'\?|\b(почему|зачем|как сделать|неге|қалай|why|how do)\b',
        'suggestion': r'предлагаю|советую|добавьте|улучшите|should|please add|ұсынам',
        'gratitude': r'спасибо|благодар|thank|рахмет|рақмет',
        'possible_spam': r'https?://\S+.*https?://|промокод|заработок|promo code|subscribe to my',
        'possible_insult': r'\b(идиот|дебил|тупица|idiot|moron|ақымақ)\b',
        'possible_aggression': r'ненавижу|убью|kill you|hate you',
        'possible_sarcasm': r'/s\b|ага,? конечно|ну да,? конечно|yeah right|sarcasm',
        'complaint': r'не работает|сломал|broken|doesn.t work|істемейді|қайтар',
    }
    found = [name for name, pattern in patterns.items() if re.search(pattern, lower)]
    if 'suggestion' in found and 'complaint' in found:
        found.append('constructive_criticism')
    return found


class TransformerPredictor:
    """Одна модель в памяти; короткие пакеты подходят CPU смартфона."""
    def __init__(self, path, threads=3, local_only=True, max_length=128):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(threads)
        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=local_only, trust_remote_code=False, fix_mistral_regex=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=local_only, trust_remote_code=False).eval()
        self.classes_ = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        if set(self.classes_) != {'negative', 'neutral', 'positive'}:
            raise ValueError('Checkpoint must contain a trained three-class sentiment head')

    def predict_proba(self, texts):
        import numpy as np
        import os
        import psutil
        from .prepare import temperature
        values = []
        with self.torch.inference_mode():
            for offset in range(0, len(texts), 2):
                heat = temperature()
                if heat is not None and heat >= 75:
                    raise RuntimeError('Анализ остановлен: температура 75 °C. Повторите после охлаждения.')
                if (psutil.virtual_memory().available < 600 * 1024**2 or
                        psutil.Process().memory_info().rss > int(os.getenv('RIA_MEMORY_LIMIT_MB', '4200')) * 1024**2):
                    raise RuntimeError('Анализ остановлен: недостаточно свободной памяти.')
                inputs = self.tokenizer(texts[offset:offset+2], padding=True, truncation=True,
                                        max_length=self.max_length, return_tensors='pt', return_token_type_ids=False)
                values.extend(self.model(**inputs).logits.softmax(-1).cpu().tolist())
        return np.asarray(values)

    def predict(self, texts):
        import numpy as np
        return np.asarray(self.classes_)[self.predict_proba(texts).argmax(axis=1)]


class Analyzer:
    def __init__(self, model_dir, threads=3):
        self.model_dir, self.threads = model_dir, threads
        self.models, self.manifest, self.cache = {}, {}, OrderedDict()
        self.explainer = None
        self.error = None
        self.reload()

    @property
    def version(self):
        return self.manifest.get('version', 'unavailable') + ':sentiment-v2'

    def reload(self):
        pointer = self.model_dir / 'active.txt'
        if not pointer.exists():
            self.error = 'Модель готовится на сервере. Повторите позже.'
            return
        version = pointer.read_text(encoding='utf-8').strip()
        if not re.fullmatch(r'[\w-]+', version):
            raise ValueError('Invalid model version')
        folder = self.model_dir / version
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        for filename, checksum in manifest['artifacts'].items():
            if filename != 'sentiment.joblib' and manifest.get('backend') != 'transformer':
                continue
            path = (folder / filename).resolve()
            if not path.is_relative_to(folder.resolve()) or sha256_file(path) != checksum:
                raise ValueError('Model checksum mismatch')
        model = (TransformerPredictor(str(folder), self.threads, max_length=manifest.get('max_length', 128)) if manifest.get('backend') == 'transformer'
                 else joblib.load(folder / 'sentiment.joblib'))
        if set(model.classes_) != {'positive', 'negative', 'neutral'}:
            raise ValueError('Invalid sentiment labels')
        self.models, self.manifest, self.error = {'sentiment': model}, manifest, None
        from .explain import Explainer
        try:
            self.explainer = None if manifest.get('backend') == 'transformer' else Explainer(model)
        except ValueError:
            self.explainer = None  # e.g. a model without TF-IDF features: explanations are reported as unavailable
        self.cache.clear()

    def probabilities(self, task, texts):
        with threadpool_limits(limits=self.threads):
            model = self.models['sentiment']
            values = model.predict_proba(texts)
        return [{str(k): float(v) for k, v in zip(model.classes_, row)} for row in values]

    def analyze(self, texts, kind='review'):
        if not self.models:
            raise RuntimeError(self.error or 'Модель недоступна.')
        result, pending = [None] * len(texts), []
        now = time.time()
        for i, text in enumerate(texts):
            key = (hashlib.sha256(text.encode()).hexdigest(), kind)
            cached = self.cache.get(key)
            if cached and now - cached[0] < 86400:
                result[i] = copy.deepcopy(cached[1])
                self.cache.move_to_end(key)
            else:
                pending.append(i)
        if not pending:
            return result
        # Не удаляем эмодзи/мат/ошибки: классификатор видит исходный контекст.
        probabilities = self.probabilities('sentiment', [texts[i] for i in pending])
        for i, probs in zip(pending, probabilities):
            lang, flags = language(texts[i]), signals(texts[i])
            label = max(probs, key=probs.get)
            confidence = probs[label]
            reason = ('language_unknown' if lang == 'unknown' else
                      'low_confidence' if confidence < .55 else
                      'ambiguous_expression' if 'possible_sarcasm' in flags else None)
            result[i] = {'sentiment': 'uncertain' if reason else label, 'confidence': confidence,
                         'language': lang, 'language_method': 'heuristic', 'reason': reason,
                         'aspects': [], 'model_version': self.version}
        clauses = []
        for i in pending:
            for clause in re.split(r'[.!?;\n]+|\b(?:но|but|бірақ|однако)\b', texts[i], flags=re.I)[:20]:
                names = [name for name, pattern in ASPECTS.items() if re.search(pattern, clause, re.I)]
                if names and clause.strip():
                    clauses.append((i, clause.strip(), names))
        if clauses:
            for (i, text, names), probs in zip(clauses, self.probabilities('sentiment', [r[1] for r in clauses])):
                label = max(probs, key=probs.get)
                if probs[label] < .6 or result[i]['reason'] in ('language_unknown', 'ambiguous_expression'):
                    label = 'uncertain'
                result[i]['aspects'].extend({'name': name, 'sentiment': label, 'evidence': text[:500]} for name in names)
        for i in pending:
            # Противоположные оценки аспектов не превращаем в уверенный общий ответ.
            if {'positive', 'negative'} <= {a['sentiment'] for a in result[i]['aspects']}:
                result[i].update(sentiment='uncertain', reason='opposing_aspect_predictions')
            self.cache[(hashlib.sha256(texts[i].encode()).hexdigest(), kind)] = (now, copy.deepcopy(result[i]))
        while len(self.cache) > 1024:
            self.cache.popitem(last=False)
        return result
