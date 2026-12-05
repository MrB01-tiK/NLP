import copy
import hashlib
import json
import re
import time
from collections import Counter, OrderedDict

import joblib
from threadpoolctl import threadpool_limits

LABELS = ['very_positive', 'positive', 'neutral', 'negative', 'very_negative', 'mixed', 'uncertain']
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
}
STOP = set('это этот эта очень просто товар для как что все уже при так еще ещё был была были мне меня его она они оно или если тоже но нет есть на не и в с а по за от из у к о the a an and or is are was were be been to of for it this that with in on my i you we they but very just not'.split())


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


class Analyzer:
    def __init__(self, model_dir, threads=3):
        self.model_dir, self.threads = model_dir, threads
        self.models, self.manifest, self.cache = {}, {}, OrderedDict()
        self.error = None
        self.reload()

    @property
    def version(self):
        return self.manifest.get('version', 'unavailable')

    def reload(self):
        pointer = self.model_dir / 'active.txt'
        if not pointer.exists():
            self.error = 'Модель ещё не обучена. Выполните python -m reviewai.training.'
            return
        version = pointer.read_text(encoding='utf-8').strip()
        if not re.fullmatch(r'[\w-]+', version):
            raise ValueError('Invalid model version')
        folder = self.model_dir / version
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        loaded = {}
        for name in manifest['tasks']:
            if name not in ('sentiment', 'rating', 'comments', 'emotion', 'toxicity'):
                continue
            path = folder / (name + '.joblib')
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['artifacts'][path.name]:
                raise ValueError('Model checksum mismatch')
            # Only locally trained, administrator-controlled artifacts are loaded.
            loaded[name] = joblib.load(path)
        for task in ('sentiment', 'comments'):
            if not set(loaded[task].classes_) <= {'positive', 'negative', 'neutral'}:
                raise ValueError('Invalid sentiment label mapping; retrain the model')
        toxicity_pointer = self.model_dir / 'toxicity.txt'
        if toxicity_pointer.exists():
            toxicity_version = toxicity_pointer.read_text(encoding='utf-8').strip()
            if not re.fullmatch(r'[\w-]+', toxicity_version):
                raise ValueError('Invalid toxicity model version')
            toxicity_dir = self.model_dir / toxicity_version
            toxicity_manifest = json.loads((toxicity_dir / 'manifest.json').read_text(encoding='utf-8'))
            path = toxicity_dir / 'toxicity.joblib'
            if hashlib.sha256(path.read_bytes()).hexdigest() != toxicity_manifest['sha256']:
                raise ValueError('Toxicity checksum mismatch')
            loaded['toxicity'] = joblib.load(path)
            if set(loaded['toxicity'].classes_) != {'0', '1'}:
                raise ValueError('Invalid toxicity label mapping')
            manifest['tasks']['toxicity'] = toxicity_manifest['task']
            manifest['sources']['sources']['textdetox'] = toxicity_manifest['source']
            manifest['version'] += '+' + toxicity_version
            manifest['limitations'] = [x.replace('and toxicity have no validated classifier', 'have no validated classifier') for x in manifest['limitations']]
            manifest['limitations'].append('Toxicity tested on TextDetox RU/EN; transfer to reviews/YouTube and Kazakh is not validated.')
        self.models, self.manifest, self.error = loaded, manifest, None
        self.cache.clear()

    def probabilities(self, task, texts):
        with threadpool_limits(limits=self.threads):
            model = self.models[task]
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
        languages = {i: language(texts[i]) for i in pending}
        task = 'comments' if kind == 'comment' else 'sentiment'
        probabilities = self.probabilities(task, [texts[i] for i in pending])
        for i, probs in zip(pending, probabilities):
            lang, flags = languages[i], signals(texts[i])
            label = max(probs, key=probs.get)
            confidence = probs[label]
            reason = None
            supported = self.manifest['tasks'][task]['languages']
            if lang not in supported:
                reason = 'language_not_validated'
            elif kind == 'comment' and not self.manifest.get('youtube_validated'):
                reason = 'youtube_domain_not_validated'
            elif confidence < .55:
                reason = 'low_confidence'
            elif 'possible_sarcasm' in flags:
                reason = 'ambiguous_expression'
            result[i] = {'sentiment': 'uncertain' if reason else label, 'confidence': confidence if not reason or reason == 'low_confidence' else None,
                         'language': lang, 'language_method': 'heuristic', 'keywords': keywords(texts[i]),
                         'emotion': 'unknown', 'emotion_confidence': None, 'toxicity': None,
                         'signals': flags, 'signals_method': 'experimental_rules', 'predicted_rating': None,
                         'rating_confidence': None, 'aspects': [], 'reason': reason,
                         'model_version': self.version, 'experimental_comment_sentiment': {'label': label, 'score': confidence} if kind == 'comment' and lang == 'en' else None}
        ratings = [i for i in pending if kind == 'review' and languages[i] in self.manifest['tasks']['rating']['languages']]
        if ratings:
            for i, probs in zip(ratings, self.probabilities('rating', [texts[i] for i in ratings])):
                rating = max(probs, key=probs.get)
                result[i]['rating_confidence'] = probs[rating]
                if probs[rating] >= .45:
                    result[i]['predicted_rating'] = int(rating)
                    if result[i]['sentiment'] in ('positive', 'negative') and int(rating) in (1, 5) and probs[rating] >= .7:
                        result[i]['sentiment'] = 'very_positive' if int(rating) == 5 else 'very_negative'
        emotion_indices = [i for i in pending if languages[i] in self.manifest['tasks']['emotion']['languages']]
        if emotion_indices:
            for i, probs in zip(emotion_indices, self.probabilities('emotion', [texts[i] for i in emotion_indices])):
                emotion = max(probs, key=probs.get)
                result[i]['emotion_confidence'] = probs[emotion]
                result[i]['emotion'] = emotion if probs[emotion] >= .55 else 'unknown'
        toxicity_indices = [i for i in pending if 'toxicity' in self.models and languages[i] in self.manifest['tasks']['toxicity']['languages']]
        if toxicity_indices:
            for i, probs in zip(toxicity_indices, self.probabilities('toxicity', [texts[i] for i in toxicity_indices])):
                result[i]['toxicity'] = probs['1']
                result[i]['toxicity_method'] = 'TextDetox RU/EN; domain transfer unvalidated'
        clauses = []
        for i in pending:
            for clause in re.split(r'[.!?;\n]+|\b(?:но|but|бірақ|однако)\b', texts[i], flags=re.I)[:30]:
                aspects = [name for name, pattern in ASPECTS.items() if re.search(pattern, clause, re.I)]
                if aspects and clause.strip():
                    clauses.append((i, clause.strip(), aspects))
        if clauses:
            clause_probs = self.probabilities(task, [r[1] for r in clauses])
            for (i, text, names), probs in zip(clauses, clause_probs):
                label = max(probs, key=probs.get)
                if probs[label] < .6 or result[i]['reason'] in ('language_not_validated', 'youtube_domain_not_validated', 'ambiguous_expression'):
                    label = 'uncertain'
                for name in names:
                    result[i]['aspects'].append({'name': name, 'sentiment': label, 'confidence': probs[max(probs, key=probs.get)], 'evidence': text[:500]})
        for i in pending:
            sentiments = {a['sentiment'] for a in result[i]['aspects']}
            if {'positive', 'negative'} <= sentiments:
                result[i]['sentiment'] = 'mixed'
                result[i]['confidence'] = None
                result[i]['reason'] = 'opposing_aspect_predictions'
            result[i]['topic'] = result[i]['aspects'][0]['name'] if result[i]['aspects'] else 'Другое'
            self.cache[(hashlib.sha256(texts[i].encode()).hexdigest(), kind)] = (now, copy.deepcopy(result[i]))
        while len(self.cache) > 2048:
            self.cache.popitem(last=False)
        return result
