"""Explanations for the TF-IDF + calibrated LinearSVC sentiment model.

Contribution of feature j to a linear score is x_j * w_j, where x_j is the TF-IDF value
and w_j is the SVM coefficient averaged over the calibration folds (or one fold, for tests).

Two weight vectors are used:
  polarity  w = coef[positive] - coef[negative]   -> colour: pulls towards positive or negative
  class     w = coef[predicted class]             -> hover hint: contribution to the predicted label

Attribution to text pieces:
  * word unigrams and bigrams: a bigram's contribution is split equally between its two tokens;
  * char_wb n-grams: every n-gram is built inside one whitespace-delimited chunk, so its share
    goes to the chunk where it occurs (exact, because char_wb never crosses whitespace).
The sum over all chunks plus the intercept equals the linear score of that fold.
"""
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

CHUNK = re.compile(r'\S+')


class Explainer:
    def __init__(self, pipeline, fold=None):
        if not isinstance(pipeline, Pipeline) or 'features' not in pipeline.named_steps:
            raise ValueError('Explainer supports the TF-IDF pipeline only')
        features = dict(pipeline.named_steps['features'].transformer_list)
        self.word, self.char = features['word'], features['char']
        if self.char.analyzer != 'char_wb':
            raise ValueError('Char n-grams cannot be attributed to words for this analyzer')
        self.classifier = pipeline.named_steps['classifier']
        self.classes = list(self.classifier.classes_)
        folds = [c.estimator for c in self.classifier.calibrated_classifiers_]
        if not all(isinstance(f, LinearSVC) for f in folds):
            raise ValueError('Explainer supports LinearSVC folds only')
        selected = folds if fold is None else [folds[fold]]
        self.n_word = len(self.word.vocabulary_)
        self.preprocess = self.word.build_preprocessor()
        self.tokenize = self.word.build_tokenizer()
        self.token_re = re.compile(self.word.token_pattern)
        self.char_analyzer = self.char.build_analyzer()
        self.char_vocab = self.char.vocabulary_
        self.word_vocab = self.word.vocabulary_
        self.names = np.empty(self.n_word, dtype=object)
        for name, index in self.word_vocab.items():
            self.names[index] = name
        self.coef = {c: np.mean([f.coef_[i] for f in selected], axis=0) for i, c in enumerate(self.classes)}
        self.intercept = {c: float(np.mean([f.intercept_[i] for f in selected])) for i, c in enumerate(self.classes)}
        self.folds = selected
        self.pos, self.neg = self.classes.index('positive'), self.classes.index('negative')

    def is_comparable(self, text):
        lower = self.preprocess(text)
        return len(lower) == len(text) and [m.group(0) for m in self.token_re.finditer(lower)] == self.tokenize(lower)

    def polarity_vector(self):
        return self.coef['positive'] - self.coef['negative']

    def polarity_intercept(self):
        return self.intercept['positive'] - self.intercept['negative']

    def transform(self, texts):
        return self.word.transform(texts), self.char.transform(texts)

    def attribute(self, text, weight_vectors):
        """Return per-chunk contributions (one list per weight vector) and per-word-feature contributions.

        weight_vectors are full-length (word + char) arrays; contributions are x_j * w_j split across chunks.
        """
        lower = self.preprocess(text)
        xw, xc = self.word.transform([text]), self.char.transform([text])
        value = {}
        for index, v in zip(xw.indices, xw.data):
            value[int(index)] = float(v)
        for index, v in zip(xc.indices, xc.data):
            value[int(index) + self.n_word] = float(v)
        chunks = [(m.start(), m.end()) for m in CHUNK.finditer(text)]
        # Positions come from the vectorizer's own token pattern on the preprocessed text; if sklearn's tokenizer
        # disagrees with that split (or preprocessing changed the length), highlights are disabled for this text.
        comparable = len(lower) == len(text) and [m.group(0) for m in self.token_re.finditer(lower)] == self.tokenize(lower)
        mass = defaultdict(lambda: defaultdict(float))
        total = Counter()

        def chunk_of(position):
            for k, (start, end) in enumerate(chunks):
                if start <= position < end:
                    return k
            return None

        if comparable:
            tokens = [(m.start(), m.group(0)) for m in self.token_re.finditer(lower)]
            tokens = [(pos, tok, chunk_of(pos)) for pos, tok in tokens]
            for _, tok, k in tokens:
                index = self.word_vocab.get(tok)
                if index is not None and k is not None:
                    mass[index][k] += 1.0
                    total[index] += 1.0
            for (_, a, ka), (_, b, kb) in zip(tokens, tokens[1:]):
                index = self.word_vocab.get(a + ' ' + b)
                if index is not None and ka is not None and kb is not None:
                    mass[index][ka] += 0.5
                    mass[index][kb] += 0.5
                    total[index] += 1.0
        for k, (start, end) in enumerate(chunks):
            for gram, count in Counter(self.char_analyzer(text[start:end])).items():
                index = self.char_vocab.get(gram)
                if index is not None:
                    mass[index + self.n_word][k] += float(count)
                    total[index + self.n_word] += float(count)

        results = [[0.0] * len(chunks) for _ in weight_vectors]
        word_contrib = {}
        for index, shares in mass.items():
            if index not in value or total[index] == 0:
                continue
            for n, w in enumerate(weight_vectors):
                contribution = value[index] * float(w[index]) if index < len(w) else 0.0
                for k, m in shares.items():
                    results[n][k] += contribution * m / total[index]
                if n == 0 and index < self.n_word:
                    word_contrib[index] = contribution
        return chunks, results, word_contrib

    def explain(self, text, predicted):
        """Polarity and predicted-class contributions for one text."""
        vectors = [self.polarity_vector(), self.coef[predicted]]
        chunks, (polarity, class_part), word_contrib = self.attribute(text, vectors)
        spans = []
        for (start, end), p, c in zip(chunks, polarity, class_part):
            if p or c:
                spans.append({'start': start, 'end': end, 'weight': round(float(p), 4), 'class_weight': round(float(c), 4)})
        top = sorted(word_contrib.items(), key=lambda item: abs(item[1]), reverse=True)[:15]
        words = [{'term': self.names[i], 'weight': round(float(c), 4)} for i, c in top if c]
        return {'chunks': spans, 'words': words, 'intercept': round(self.polarity_intercept(), 4),
                'predicted': predicted, 'comparable_offsets': self.is_comparable(text)}

    def term_scores(self, texts, min_docs=3, top=10):
        """Word n-grams with the largest summed polarity contribution across a set of texts."""
        xw = self.word.transform(texts)
        document_frequency = np.asarray((xw > 0).sum(axis=0)).ravel()
        column_sum = np.asarray(xw.sum(axis=0)).ravel()
        return aggregate_terms(self.names, column_sum * self.polarity_vector()[:self.n_word],
                               document_frequency, min_docs=min_docs, top=top)


def aggregate_terms(names, scores, document_frequency, min_docs=3, top=10):
    """Pick the top positive and negative terms that occur in at least `min_docs` texts.

    names, scores and document_frequency are parallel arrays; scores are summed polarity contributions.
    """
    keep = np.asarray(document_frequency) >= min_docs
    rows = [(str(names[i]), float(scores[i]), int(document_frequency[i]))
            for i in np.flatnonzero(keep) if scores[i] != 0]

    def entry(name, score, docs):
        return {'term': name, 'score': round(score, 4), 'docs': docs, 'kind': 'bigram' if ' ' in name else 'word'}

    positive = sorted((r for r in rows if r[1] > 0), key=lambda r: r[1], reverse=True)[:top]
    negative = sorted((r for r in rows if r[1] < 0), key=lambda r: r[1])[:top]
    return {'positive': [entry(*r) for r in positive], 'negative': [entry(*r) for r in negative]}


def verdict(statistics, terms=None):
    """One sentence built from a fixed template: shares and top words, no generative model."""
    n = statistics.get('processed', 0)
    if not n:
        return None
    pct = statistics['percentages']
    pos, neg = round(pct['positive']), round(pct['negative'])
    if pos >= 50 and pos >= 2 * neg:
        text = f'В целом положительно: {pos}% текстов позитивны.'
    elif neg >= 50 and neg >= 2 * pos:
        text = f'В целом отрицательно: {neg}% текстов негативны.'
    elif abs(pos - neg) < 10:
        text = f'Мнения разделились: {pos}% позитивных и {neg}% негативных.'
    else:
        text = f'Смешанная картина: {pos}% позитивных, {neg}% негативных.'
    if terms:
        praise = [t['term'] for t in terms.get('positive', [])[:2]]
        criticism = [t['term'] for t in terms.get('negative', [])[:2]]
        if praise:
            text += f' Чаще хвалят «{" и ".join(praise)}».'
        if criticism:
            text += f' Чаще критикуют «{" и ".join(criticism)}».'
    if n < 20:
        text = 'Выборка мала, вывод предварительный. ' + text
    return text
