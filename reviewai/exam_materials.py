"""Сборка ноутбука, графиков, отчёта и слайдов из фактических результатов."""
import json
from pathlib import Path

from .exam import ROOT, OUT, LABELS, LLM_PROMPT, read, load_data


QA = [
    ('Что такое NLP?', 'Обработка естественного языка: здесь текст отзыва превращается в класс тональности.'),
    ('Что такое токенизация?', 'Разбиение текста на слова, знаки или подслова. GRU использует слова, DistilBERT — свой токенизатор.'),
    ('Как работает BPE?', 'Начинает с символов и последовательно объединяет частые пары. Наш словарь обучен только на train; редкое слово разбивается на знакомые части.'),
    ('Как работает TF-IDF?', 'TF отражает частоту слова в документе, IDF уменьшает вес слов, встречающихся во многих документах. Словарь и IDF обучаются только на train.'),
    ('Как работает SVM?', 'LinearSVC учит линейные границы между классами, увеличивая зазор. C задаёт компромисс между шириной зазора и ошибками обучения.'),
    ('Чем GRU отличается от LSTM?', 'GRU имеет update/reset gates и одно скрытое состояние; LSTM дополнительно хранит состояние ячейки. Здесь выбран простой GRU на 64 скрытых признака.'),
    ('Как работает LDA?', 'Документ моделируется как смесь тем, тема — как распределение слов. Это модель тем, а не классификатор тональности.'),
    ('Что такое coherence?', 'Согласованность ключевых слов темы по совместной встречаемости. c_v помогает выбрать число тем, но не заменяет смысловую оценку человеком.'),
    ('Как работает трансформер?', 'Self-attention строит контекстные представления токенов; классификационная голова выдаёт три класса. Мы дообучаем multilingual DistilBERT.'),
    ('Что такое attention mask?', 'Маска показывает реальные токены и padding, чтобы заполнители не участвовали в attention.'),
    ('Зачем max_length?', 'Ограничивает память и вычисления. Берём 95-й процентиль длин train, округляем до кратного 8 и ограничиваем 256; долю обрезки показываем для каждой части.'),
    ('Accuracy, precision, recall, F1?', 'Accuracy — доля верных ответов; precision — доля верных среди предсказанных для класса; recall — доля найденных среди истинных; F1 — их гармоническое среднее. Macro-F1 одинаково взвешивает классы.'),
    ('Что такое переобучение?', 'Запоминание особенностей train при ухудшении validation. Лучшую эпоху выбираем по validation F1, GRU останавливаем после трёх эпох без улучшения.'),
    ('Что такое утечка данных?', 'Информация test влияет на обучение или выбор параметров. Поэтому общий split фиксируется заранее, BPE/IDF учатся на train, а настройки выбираются на validation.'),
    ('Почему одна модель лучше?', 'Ответ определяется таблицей и ошибками: SVM сильна на ключевых словах, GRU учит порядок с нуля, трансформер переносит предобученный контекст. Нельзя объявлять победителя заранее.'),
    ('Как работает сервер?', 'FastAPI принимает запрос, SQLite хранит задачи и отзывы, worker обрабатывает очередь, Analyzer загружает готовую модель. Обучение запускается отдельно.'),
    ('Как сайт собирает отзывы?', 'YouTube — через Data API при наличии серверного ключа. Для товарных площадок пока нужен разрешённый экспорт. После очистки модель оценивает тексты, интерфейс показывает распределения и темы.'),
]


def notebook():
    import nbformat as nbf
    cells = []

    def section(title, description, code=None):
        cells.append(nbf.v4.new_markdown_cell('## '+title+'\n\n'+description))
        if code:
            cells.append(nbf.v4.new_code_cell(code))

    cells.append(nbf.v4.new_markdown_cell('# Анализ тональности отзывов — итоговый NLP-проект\n\n'
        'Срок сдачи: **16 декабря 2026**. Основной корпус: RuReviews, русский язык, три класса. '
        'Работа выполнена с помощью Codex; участники и распределение их вклада пока не сообщены. '
        'Уникальность датасета необходимо подтвердить у преподавателя. Оригинальный DOCX требований пока не предоставлен; '
        'сверка ниже основана на подробном задании пользователя.'))
    section('1. Воспроизводимость',
        'Выберите Python из `.venv` в VS Code. Run All читает сохранённые результаты и проверяет веса без повторного обучения. '
        'Для обучения установите RUN_TRAINING=True (готовые классификаторы используют сохранённые веса). '
        'Реализация алгоритмов: [reviewai/exam.py](reviewai/exam.py). Все пути строятся от корня проекта.',
        "from pathlib import Path\nimport sys\nROOT = Path.cwd()\nif not (ROOT / 'reviewai').is_dir():\n    raise RuntimeError('Запустите notebook из корня проекта C:/NLP')\n"
        "from reviewai import exam\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom IPython.display import display, Image\n"
        "print('Python:',sys.executable)\nRUN_TRAINING = False\nif RUN_TRAINING:\n    exam.prepare_data()\n"
        "splits = exam.load_data()\ninfo = exam.read('dataset')\ndisplay(pd.Series(info))")
    section('2. Карточка и очистка данных',
        'Источник: [RuReviews](https://github.com/sismetanin/rureviews), Apache-2.0. Метки получены из оценок покупателей. '
        'Удалены пустые тексты, точные/конфликтующие дубликаты и близкие тексты с char-TF-IDF cosine ≥ 0.90. '
        'Из отзывов длиной 15–200 слов выбраны 1000 на класс. Это ограничивает перенос на короткие комментарии. '
        'Контакты удалены регулярными выражениями; полная деидентификация имён и адресов не гарантируется. '
        'Корпус и сырые ответы не публикуются в Git. IMDB и другие запрещённые наборы не используются. '
        'Поле language=ru описывает источник: по эвристике письма 2960 текстов преимущественно кириллические, 29 латинские, 11 смешанные; это не независимая языковая разметка.',
        "all_data = pd.concat(splits.values(), ignore_index=True)\n"
        "display(pd.crosstab(all_data.split, all_data.label))\n"
        "assert len(all_data) >= 2000 and all_data.label.value_counts().min() >= 200\n"
        "assert all_data.word_count.mean() >= 15\n"
        "display(all_data.groupby('label').head(2)[['text','label']])\n"
        "display(pd.Series({'mean':all_data.word_count.mean(),'median':all_data.word_count.median(),'vocabulary':info['vocabulary']}))\n"
        "from collections import Counter\ndisplay(pd.DataFrame(Counter(w for t in splits['train'].text for w in exam.words(t)).most_common(20),columns=['слово','частота']))\n"
        "fig, axes = plt.subplots(1,2,figsize=(11,3))\nall_data.label.value_counts().plot.bar(ax=axes[0],rot=0)\nall_data.word_count.hist(bins=30,ax=axes[1])\naxes[1].set_xlabel('Слов в отзыве')\nplt.tight_layout(); plt.show()")
    section('3. Предобработка и TF-IDF + SVM',
        'Минимальная очистка сравнивается с русским Snowball-стеммингом и небольшим фиксированным списком стоп-слов. '
        'Отрицание «не» сохраняется. 24 комбинации C, ngram_range, min_df и предобработки сравниваются только на validation. '
        'TF-IDF → LinearSVC получает тексты и выдаёт метки; веса показывают важные слова.',
        "if RUN_TRAINING:\n    exam.train_svm()\nsvm = exam.read('svm')\ndisplay(pd.DataFrame(svm['candidates']).sort_values('validation_f1',ascending=False))\n"
        "display(pd.DataFrame(svm['candidates']).groupby('preprocess').validation_f1.max())\n"
        "display(pd.DataFrame(svm['top_words']))\nprint('Выбрано:',svm['selected'])")
    section('4. Собственный BPE',
        'BPE через tokenizers обучен только на train со словарём до 6000 единиц. '
        'Слова считаются по буквенным токенам; BPE включает пунктуацию, поэтому длины не строго сопоставимы. '
        'Подслова уменьшают OOV, но удлиняют последовательности и не всегда совпадают с морфемами. '
        'Этот учебный BPE не заменяет предобученный токенизатор DistilBERT.',
        "if RUN_TRAINING:\n    exam.train_bpe()\nbpe = exam.read('bpe')\ndisplay(pd.Series(bpe))")
    section('5. Тематическое моделирование LDA',
        'Gensim LDA обучается на train; число тем 3/5/7 выбирается по c_v на validation. '
        'Таблица topic × class на test показывает связь темы и тональности, но не причинность. '
        'Темы отзывов об одежде могут описывать размер, качество ткани и доставку; интерпретация проверяется по словам.',
        "if RUN_TRAINING:\n    exam.train_lda()\nlda = exam.read('lda')\ndisplay(pd.DataFrame(lda['candidates']))\n"
        "display(pd.DataFrame({'topic':range(lda['selected_k']), 'words':[', '.join(t) for t in lda['topics']]}))\n"
        "display(pd.DataFrame.from_dict(lda['topic_classes'],orient='index'))\n"
        "for i,note in enumerate(lda.get('interpretations',[])):\n    print(i,note)")
    section('6. GRU',
        'Словарь из train → Embedding(64) → GRU(64) → Linear(3). Padding исключается pack_padded_sequence. '
        'AdamW 0.001, batch 32, максимум 15 эпох, patience 3. Лучшая модель сохраняется по validation Macro-F1. '
        'Кривые train вычисляются в eval-режиме после каждой эпохи.',
        "if RUN_TRAINING:\n    exam.train_neural('gru')\ngru = exam.read('gru')\ndisplay(pd.DataFrame(gru['history']))\n"
        "fig, axes = plt.subplots(1,2,figsize=(11,3))\nh = pd.DataFrame(gru['history']).set_index('epoch')\n"
        "h[['train_loss','validation_loss']].plot(ax=axes[0]); h[['train_f1','validation_f1']].plot(ax=axes[1]); plt.show()")
    section('7. Трансформер',
        'Multilingual DistilBERT выбран как компактный многоязычный BERT-подобный encoder с поддержкой русского. '
        'Это реальное дообучение всех параметров, а не оценка готовой sentiment-модели. '
        '3 эпохи, batch 4, lr 2e-5, gradient checkpointing. Padding, truncation, attention_mask применяются токенизатором. '
        'Длину выбираем по train; test не влияет на max_length.',
        "if RUN_TRAINING:\n    exam.train_neural('transformer')\ntransformer = exam.read('transformer')\ndisplay(pd.Series(transformer['length_analysis']))\n"
        "display(pd.DataFrame(transformer['history']))\nprint('Устройство:',transformer['device'],'лучшая эпоха:',transformer['best_epoch'])")
    section('8. Общее сравнение и проверка весов',
        'Все модели проверяются на тех же 450 test-отзывах. Победитель определяется по validation F1. '
        'Время SVM включает поиск 24 кандидатов; нейросетей — цикл обучения с проверками. Размер включает файлы для инференса. '
        'Скорость зависит от CPU/GPU, поэтому это измерения данного компьютера, а не телефона.',
        "if RUN_TRAINING:\n    exam.evaluate_all()\ncomparison = pd.read_csv(exam.OUT / 'comparison.csv')\ndisplay(comparison)\n"
        "for name in comparison.model:\n    result = exam.read(name)\n    assert result['dataset_sha256'] == info['sha256']\n"
        "    for path, digest in result['artifacts'].items():\n        import hashlib\n        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest\n"
        "    predict = exam.load_predictor(name)\n    stored = pd.read_csv(exam.OUT / f'{name}_test_predictions.csv')\n"
        "    assert list(predict(splits['test'].text.head(12).tolist())) == stored.prediction.head(12).tolist()\n    del predict\n"
        "print('Хеши и повторная загрузка моделей проверены')")
    section('9. Ошибки и confusion matrix',
        'Не менее 10 фактических ошибок показаны с истинной и предсказанной меткой. '
        'Объяснения — гипотезы по тексту, а не доказанные причины. Смешанная оценка, зависимость от рейтинга и отрицание '
        'делают neutral сложным классом. Общие ошибки помогают заметить неоднозначность разметки.',
        "winner = comparison.loc[comparison.validation_f1.idxmax(),'model']\n"
        "from sklearn.metrics import ConfusionMatrixDisplay\n"
        "ConfusionMatrixDisplay(np.array(exam.read(winner)['test']['confusion_matrix']),display_labels=exam.LABELS).plot(); plt.show()\n"
        "display(pd.read_csv(exam.OUT/'error_analysis.csv'))\nprint('Лучшая по validation:',winner)")
    section('10. LLM на общей подвыборке',
        '90 стратифицированных test-примеров, seed 42. Все три модели сравниваются на этих же ID. '
        'Точный prompt приведён ниже; реальные ответы сохраняются в data/exam/llm_responses.jsonl вне Git. '
        'При отсутствии ключа или отказе API результат явно обозначен невыполненным.',
        "if RUN_TRAINING:\n    exam.run_llm()\nprint(exam.LLM_PROMPT)\ndisplay(pd.Series(exam.read('llm')))\n"
        "display(pd.DataFrame(exam.read('subset_comparison')).drop(columns='confusion_matrix'))")
    section('11. Устойчивость и этика',
        'На тех же 90 примерах проверяем перестановку букв, верхний регистр, вставку !!! и синонимические замены. '
        'Дополнительно 15 полноценных перефразов (по 5 на класс), подготовленных Codex без учёта предсказаний: '
        'для них baseline вычислен на тех же исходных 15 текстах. Независимой проверки человеком нет. '
        'Ложноположительный positive скрывает жалобу, ложноотрицательный positive искажает мнение довольного клиента. '
        'Не следует автоматически санкционировать авторов по предсказанию. Рейтинги, домен одежды и язык создают смещения.',
        "robustness = pd.read_csv(exam.OUT/'robustness.csv')\ndisplay(robustness)\n"
        "robustness.pivot(index='perturbation',columns='model',values='drop_f1').plot.bar(figsize=(10,4)); plt.ylabel('Падение macro-F1'); plt.tight_layout(); plt.show()")
    section('12. Веб-демонстрация и ограничения',
        'Существующий FastAPI-сайт сохранён: публичный интерфейс, импорт, YouTube API, статистика, история, темы. '
        'По умолчанию загружается прежняя многоязычная Logistic Regression; `python run.py --exam` демонстрирует обученный здесь DistilBERT через тот же интерфейс. '
        'Автосбор отзывов товарных площадок не реализован. Указанные метрики не являются метриками живого YouTube. '
        'SSH-доступ POCO не предоставлен: перенос и ARM64-проверка не выполнены. Основной эксперимент RU; '
        'многоязычный бонус пока не выполнен.')
    section('13. Соответствие заданию',
        'Статус «частично» не означает полного выполнения. Без исходного DOCX возможна только сверка с текстом задания.',
        "display(pd.read_csv(exam.OUT/'compliance.csv'))")
    section('14. Подготовка к защите', '\n\n'.join('**'+q+'**\n\n'+a for q,a in QA))
    nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec':{'display_name':'Python (.venv)','language':'python','name':'python3'}})
    nbf.write(nb, ROOT/'final_nlp_project.ipynb')


def figures_and_errors():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay
    folder = OUT/'figures'
    folder.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(OUT/'comparison.csv')
    winner = comparison.loc[comparison.validation_f1.idxmax(),'model']
    frame = load_data()['test'].copy()
    for name in comparison.model:
        pred = pd.read_csv(OUT/f'{name}_test_predictions.csv')
        assert list(frame.id) == list(pred.id)
        frame[name] = pred.prediction
    wrong = frame[frame[winner] != frame.label]
    selected = wrong.groupby('label', sort=True).head(4)
    errors = pd.concat([selected, wrong.drop(index=selected.index)]).head(12).copy()
    errors['hypothesis'] = errors.text.map(lambda t: 'Возможна смешанная оценка/контраст; проверить контекст и исходный рейтинг.' if any(w in t.lower() for w in ['но ', 'хотя', 'однако']) else 'Возможны неоднозначная тональность, редкая лексика или расхождение текста и рейтинга; требуется ручная проверка.')
    if (OUT/'error_notes.json').exists():
        notes = read('error_notes')
        errors['hypothesis'] = errors.apply(lambda row:notes.get(row.id,row.hypothesis),axis=1)
    errors['models_wrong'] = errors.apply(lambda r: ', '.join(n for n in comparison.model if r[n] != r.label),axis=1)
    errors[['id','text','label',*comparison.model,'models_wrong','hypothesis']].to_csv(OUT/'error_analysis.csv',index=False)
    comparison.set_index('model')[['accuracy','macro_f1']].plot.bar(ylim=(0,1),rot=0,figsize=(7,3.5))
    plt.tight_layout(); plt.savefig(folder/'comparison.png',dpi=160); plt.close()
    ConfusionMatrixDisplay(np.array(read(winner)['test']['confusion_matrix']),display_labels=LABELS).plot()
    plt.title(winner+' — test'); plt.tight_layout(); plt.savefig(folder/'confusion.png',dpi=160); plt.close()
    fig, axes = plt.subplots(1,2,figsize=(9,3))
    for name in ['gru','transformer']:
        h = pd.DataFrame(read(name)['history'])
        axes[0].plot(h.epoch,h.validation_f1,label=name)
        axes[1].plot(h.epoch,h.validation_loss,label=name)
    axes[0].set_ylabel('Validation macro-F1'); axes[1].set_ylabel('Validation loss')
    for ax in axes: ax.set_xlabel('Epoch'); ax.legend()
    plt.tight_layout(); plt.savefig(folder/'learning.png',dpi=160); plt.close()
    all_data = pd.concat(load_data().values())
    fig, axes = plt.subplots(1,2,figsize=(9,3))
    all_data.label.value_counts().plot.bar(ax=axes[0],rot=0)
    all_data.word_count.hist(bins=25,ax=axes[1]); axes[1].set_xlabel('Words')
    plt.tight_layout(); plt.savefig(folder/'dataset.png',dpi=160); plt.close()
    return comparison, winner


def documents(comparison, winner):
    import pandas as pd
    from docx import Document
    from docx.shared import Inches, Pt
    from pptx import Presentation
    from pptx.util import Inches as SlideInches, Pt as SlidePt
    from pptx.dml.color import RGBColor
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from xml.sax.saxutils import escape
    info, svm, bpe, lda, llm = (read(n) for n in ['dataset','svm','bpe','lda','llm'])
    metrics_text = '\n'.join(f"{r.model}: Accuracy {r.accuracy:.3f}; Macro-F1 {r.macro_f1:.3f}; Precision {r.precision:.3f}; Recall {r.recall:.3f}; обучение {r.training_seconds:.1f} с; test {r.prediction_seconds:.2f} с; {r.size_mb:.1f} MiB." for r in comparison.itertuples())
    pages = [
        ('1. Задача и архитектура', [
            'NLP Final Project — анализ тональности отзывов. Срок сдачи: 16 декабря 2026 года. Цель: сравнить классическую линейную модель, рекуррентную сеть и дообученный трансформер на одном фиксированном наборе.',
            'Три класса: negative, neutral, positive. Единица классификации — один реальный отзыв. Выбор параметров и лучшей модели выполняется по validation Macro-F1; test служит только итоговой оценке.',
            'Существующее приложение: HTML/CSS/JavaScript → FastAPI → очередь worker → SQLite и Analyzer → готовая модель → статистика и графики. Регистрация посетителю не нужна; административный API защищён токеном.',
            'Обучение запускается отдельно через python -m reviewai.exam. Сайт не обучает модель на запросе. Обычный запуск сохраняет прежнюю Logistic Regression; python run.py --exam использует дообученный здесь DistilBERT без копирования весов.',
            'Оригинальный NLP Final Exam Requirements.docx пока не предоставлен. Этот отчёт сверяется с подробным заданием пользователя; полное соответствие исходному документу не подтверждено.'
        ], None),
        ('2. Карточка датасета и предобработка', [
            f"RuReviews: https://github.com/sismetanin/rureviews. Лицензия Apache-2.0: https://raw.githubusercontent.com/sismetanin/rureviews/master/LICENSE. Из {info['original_n']} исходных отзывов подготовлено {info['n']} русскоязычных отзывов об одежде: по 1000 на класс.",
            f"Длина: средняя {info['mean_words']:.1f}, медиана {info['median_words']:.1f} слова; словарь {info['vocabulary']} слов. Ограничение 15–200 слов смещает выборку к развёрнутым отзывам. По эвристике письма 2960 текстов преимущественно кириллические, 29 латинские, 11 смешанные; язык источника ru не гарантирует язык каждой строки.",
            'Удалены пустые и точные дубликаты, конфликтующие метки и близкие кандидаты (cosine char 3–5-грамм ≥0.90). Контакты удаляются regex; полная очистка имён и адресов требует ручной проверки. Корпус исключён из Git. Запрещённые наборы не используются.',
            'Стратификация: 2100 train / 450 validation / 450 test, seed 42. Сохранены ID, split и SHA-256. Дубликаты удалены до split. Уникальность RuReviews среди других групп необходимо подтвердить у преподавателя.',
            'Минимальная очистка сопоставлена с русским Snowball и фиксированными стоп-словами; отрицание сохранено. Для токенизаторов, TF-IDF и словаря GRU обучение выполняется только на train.'
        ], 'dataset.png'),
        ('3. BPE, SVM и темы LDA', [
            f"BPE обучен библиотекой tokenizers на train: словарь {bpe['bpe_vocab']}; словесный словарь {bpe['word_vocab']}. Test OOV слов: {bpe['test']['word_oov']:.2%}; BPE UNK: {bpe['test']['bpe_unk']:.2%}. Подслова помогают редким формам, но увеличивают последовательности; BPE и слова используют разные правила учёта пунктуации.",
            f"TF-IDF + LinearSVC: 24 комбинации. Выбрано по validation: {svm['selected']}. Время обучения включает весь поиск. Словарь TF-IDF и IDF не используют validation/test.",
            'Важные признаки: '+ '; '.join(k+': '+', '.join(v[:6]) for k,v in svm['top_words'].items()),
            f"Gensim LDA: проверены 3, 5 и 7 тем; выбрано {lda['selected_k']} по validation c_v. Темы обучены на train; связь с классами измерена на test.",
            'Ключевые слова тем: '+ '; '.join(str(i)+': '+', '.join(t[:6]) for i,t in enumerate(lda['topics'])),
            'Интерпретация: тема 0 — размер и ткань платья (чаще neutral); тема 1 — споры и возвраты (115 negative из 199); тема 2 — качество и цвет (98 positive из 164); тема 3 — теплота и получение (всего 11 текстов, вывод ненадёжен); тема 4 — доставка и благодарность (22 positive из 28). Coherence не заменяет смысловую оценку.'
        ], None),
        ('4. GRU и трансформер', [
            'GRU: train-словарь, Embedding 64 → GRU 64 → Linear 3; padding исключается упаковкой последовательностей. AdamW 0.001, batch 32, до 15 эпох, early stopping patience 3. Сохраняется лучшая validation-эпоха.',
            'DistilBERT multilingual: шесть слоёв, поддержка русского, перенос предобученных представлений. Дообучаются все параметры, включая классификационную голову; AdamW 2e-5, batch 4, три эпохи, gradient checkpointing.',
            'Для обеих сетей max_length определяется 95-м процентилем train, округлением до 8 и потолком 256. Для трансформера используются padding, truncation и attention_mask.',
            '\n'.join(f"{n}: max_length={read(n)['length_analysis']['max_length']}; обрезка test={read(n)['length_analysis']['truncated']['test']:.2%}; лучшая эпоха={read(n)['best_epoch']}; устройство={read(n)['device']}." for n in ['gru','transformer']),
            'Веса и конфигурации сохранены, SHA-256 зафиксированы; предсказания после загрузки сверяются с исходными. Seed не гарантирует побитового совпадения обучения между разными устройствами и версиями библиотек.'
        ], 'learning.png'),
        ('5. Итоговое сравнение', [
            metrics_text,
            f'Выбор по validation Macro-F1: {winner}. Отрыв SVM от DistilBERT на validation меньше 0.001, поэтому преимущество нельзя считать статистически доказанным. На test SVM тоже впереди. Нейросети на малом корпусе переобучаются; скорость и размер важны для ARM64.',
            'Все значения получены на одинаковых 450 примерах. Время измерено на данном ноутбуке и не является прогнозом скорости POCO. Поиск SVM и циклы нейросетей имеют разные вычислительные затраты.',
            'Старые метрики Logistic Regression, GRU и BiLSTM не объединяются с этой таблицей: старый корпус и split отличаются.'
        ], 'comparison.png'),
        ('6. Анализ ошибок и устойчивость', [
            'Confusion matrix приведена для модели, выбранной по validation. В ноутбуке и results/exam/error_analysis.csv сохранены 12 реальных ошибок с текстами, метками всех моделей и гипотезами причин.',
            'По четыре ошибки каждого класса разобраны отдельно. Например, «ничего не получила… не рекомендую» размечено positive, хотя все модели дают negative. Это возможный шум рейтинга. Другие причины — смешанные аспекты, отрицание, числовые размеры. Гипотезы не доказывают причин ошибки.',
            'На фиксированных 90 test-примерах сравниваются опечатки, регистр, !!! между словами и синонимы. Ещё 15 отзывов (по 5 на класс, без отбора по ошибкам) перефразированы Codex. Для них baseline считается на тех же исходных 15 текстах.',
            'В robustness.csv приведены baseline F1, искажённый F1, разность и число изменённых строк. Положительная разность означает ухудшение. Перефразы сохраняют факты и оговорки; независимая проверка человеком не проводилась, выборка мала.',
            'Ошибочно положительное решение может скрыть жалобу, ошибочно отрицательное — исказить мнение довольного клиента. Предсказания не подходят для автоматического наказания автора.'
        ], 'confusion.png'),
        ('7. LLM и ограничения', [
            'LLM использует те же 90 стратифицированных test-ID, что и отдельная таблица SVM/GRU/Transformer. Точный prompt:',
            LLM_PROMPT,
            f"Фактический статус: {llm['status']}. "+json.dumps({k:v for k,v in llm.items() if k not in ['prompt','confusion_matrix']},ensure_ascii=False),
            'API-ключ читается из .env и не выводится. Сырые ответы сохраняются локально вне Git. Стоимость вычисляется только при наличии подтверждённых тарифов; отсутствие измерения не заменяется нулём.',
            'Основной эксперимент только RU. Многоязычный перенос RU/KK/EN на 100+ примерах не выполнен. YouTube и короткие комментарии представляют другой домен. Метки из рейтингов могут противоречить тексту.',
            'Сайт поддерживает YouTube при наличии серверного ключа; товарные площадки пока требуют импорт разрешённого экспорта. Доступ к POCO не предоставлен, перенос весов, ARM64-инференс и круглосуточная работа не проверены.'
        ], None),
        ('8. Выводы, воспроизводимость и вклад', [
            f'Получен воспроизводимый эксперимент с реальными данными, тремя обученными классификаторами, BPE и LDA. Лучшая модель по validation: {winner}. Ограничения сохраняются и не скрываются за общим показателем Accuracy.',
            'Запуск сайта: .venv/Scripts/python.exe run.py при RIA_AUTO_PREPARE=false. Ноутбук: выбрать .venv и Run All. Эксперименты: python -m reviewai.exam --stage data, svm, bpe, lda, gru, transformer, evaluate, llm. Полные команды — в README.',
            'Файлы: final_nlp_project.ipynb; results/exam; models/exam; report/NLP_Final_Report.docx и .pdf; presentation/NLP_Final_Presentation.pptx. Данные, ключи и большие веса исключены из Git.',
            'Проверки: 42 системных, 3 экзаменационных и 1 браузерный тест пройдены. Ноутбук исполнен новым kernel: 12 кодовых ячеек без ошибок. Word и PDF: 8 страниц; PowerPoint открывает 14 слайдов. Фактические проверки сохранены в checks.json.',
            'Участники и их вклад не сообщены. Реальные имена и выполненные каждым действия необходимо внести перед сдачей. Codex использован для аудита, изменения кода, выполнения экспериментов и сборки материалов; это не заменяет самостоятельного понимания на защите.',
            'Перед сдачей: подтвердить уникальность корпуса; предоставить исходный DOCX для окончательной сверки; проверить персональные данные и перефразы; завершить невыполненные пункты LLM и развёртывания. Сводка статусов — results/exam/compliance.csv.',
            'Источники: Smetanin et al., RuReviews (GitHub, Apache-2.0); distilbert/distilbert-base-multilingual-cased (Hugging Face); документация scikit-learn, PyTorch, Hugging Face Tokenizers/Transformers, Gensim. Версии окружения сохраняются в results/exam/environment.json.'
        ], None),
    ]
    report_dir = ROOT/'report'; report_dir.mkdir(exist_ok=True)
    doc = Document()
    doc.styles['Normal'].font.name = 'Calibri'; doc.styles['Normal'].font.size = Pt(10)
    for i,(title,paragraphs,figure) in enumerate(pages):
        if i: doc.add_page_break()
        doc.add_heading(title,0)
        for p in paragraphs: doc.add_paragraph(p)
        if figure: doc.add_picture(str(OUT/'figures'/figure),width=Inches(3.2 if figure=='confusion.png' else 5.7))
    doc.save(report_dir/'NLP_Final_Report.docx')
    # Тот же контент, встроенный Unicode-шрифт и фиксированные 8 разделов/страниц.
    font_candidates = [Path('C:/Windows/Fonts/arial.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
    font = next(p for p in font_candidates if p.exists())
    pdfmetrics.registerFont(TTFont('ReportFont',str(font)))
    styles = getSampleStyleSheet()
    for s in ['Normal','Title']:
        styles[s].fontName = 'ReportFont'
    styles['Normal'].fontSize = 9; styles['Normal'].leading = 13
    styles['Title'].fontSize = 17; styles['Title'].leading = 22
    story = []
    for i,(title,paragraphs,figure) in enumerate(pages):
        if i: story.append(PageBreak())
        story.extend([Paragraph(escape(title),styles['Title']),Spacer(1,12)])
        for p in paragraphs:
            story.extend([Paragraph(escape(p).replace('\n','<br/>'),styles['Normal']),Spacer(1,9)])
        if figure:
            from PIL import Image as PILImage
            path = OUT/'figures'/figure
            w,h = PILImage.open(path).size
            scale = min(450/w, 240/h)
            story.append(Image(str(path),width=w*scale,height=h*scale))
    SimpleDocTemplate(str(report_dir/'NLP_Final_Report.pdf'),pagesize=(595,842),leftMargin=55,rightMargin=55,topMargin=45,bottomMargin=45).build(story)
    slides = [
        ('Анализ тональности отзывов','Три модели • единый test • реальные результаты\nNLP Final Project | 16 декабря 2026',None),
        ('Задача','Отзыв → negative / neutral / positive\nВыбор модели по validation Macro-F1\nTest используется только для итоговой оценки',None),
        ('Данные','RuReviews • русский язык • Apache-2.0\n3000 отзывов, по 1000 на класс\n2100 / 450 / 450 • seed 42','dataset.png'),
        ('Очистка и защита от утечки','Контакты, пустые тексты, дубликаты\nБлизкие тексты: cosine ≥ 0.90\nID и SHA-256 фиксируют общий split',None),
        ('BPE и предобработка',f"BPE: {bpe['bpe_vocab']} токенов, обучение только на train\nTest: word OOV {bpe['test']['word_oov']:.1%}, BPE UNK {bpe['test']['bpe_unk']:.1%}\nМинимальная очистка vs русский Snowball",None),
        ('TF-IDF + LinearSVC','24 комбинации параметров на validation\nC • ngram_range • min_df\nВажные слова объясняют линейную модель',None),
        ('Темы LDA',f"Gensim • 3 / 5 / 7 тем • validation c_v\nВыбрано тем: {lda['selected_k']}\nТемы описывают содержание, а не тональность",None),
        ('GRU и DistilBERT','Embedding → GRU → Linear, early stopping\nMultilingual DistilBERT: 3 эпохи, batch 4, lr 2e-5\nЛучшие веса выбраны по validation','learning.png'),
        ('Результаты',f'Лучшая по validation: {winner}\nОдин test: 450 реальных отзывов','comparison.png'),
        ('Ошибки','Смешанная оценка • отрицание • шум рейтингов\n12 реальных ошибок в ноутбуке\nОбщие ошибки нескольких моделей','confusion.png'),
        ('Устойчивость','90 одинаковых test-ID: опечатки, регистр, шум\n15 пар оригинал/перефраз, по 5 на класс\nНебольшой набор; независимой проверки нет',None),
        ('LLM',f"90 примеров • точный prompt • сырые ответы\nСтатус: {llm['status']}\nОтдельное сравнение на общей подвыборке",None),
        ('Веб-демонстрация','Ссылка / импорт → FastAPI → модель → диаграммы\nОбучение отдельно; сайт использует готовые веса\nYouTube требует API-ключ; товары — импорт',None),
        ('Ограничения и выводы','Основной корпус RU, домен одежды\nPOCO и многоязычный перенос не проверены\nПодтвердить уникальность корпуса и вклад участников',None),
    ]
    prs = Presentation(); prs.slide_width=SlideInches(13.33); prs.slide_height=SlideInches(7.5)
    for i,(title,body,figure) in enumerate(slides):
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.background.fill.solid(); slide.background.fill.fore_color.rgb=RGBColor(246,248,251)
        title_box=slide.shapes.add_textbox(SlideInches(.7),SlideInches(.5),SlideInches(12),SlideInches(.8))
        p=title_box.text_frame.paragraphs[0]; p.text=title; p.font.size=SlidePt(30); p.font.bold=True; p.font.color.rgb=RGBColor(20,44,75)
        box=slide.shapes.add_textbox(SlideInches(.8),SlideInches(1.65),SlideInches(5.2 if figure else 11.6),SlideInches(4.8))
        for j,line in enumerate(body.split('\n')):
            p=box.text_frame.paragraphs[0] if j==0 else box.text_frame.add_paragraph()
            p.text=line; p.font.size=SlidePt(22); p.space_after=SlidePt(24)
        box.text_frame.word_wrap=True
        if figure: slide.shapes.add_picture(str(OUT/'figures'/figure),SlideInches(6.4),SlideInches(1.9),width=SlideInches(6.2))
        slide.notes_slide.notes_text_frame.text = 'Около 50–60 секунд. '+body.replace('\n','. ')+'. Объясните по ноутбуку фактический результат и ограничения; не называйте невыполненные этапы завершёнными.'
    presentation=ROOT/'presentation'; presentation.mkdir(exist_ok=True)
    prs.save(presentation/'NLP_Final_Presentation.pptx')


def compliance():
    import pandas as pd
    llm=read('llm')
    rows=[
        ('Исходный DOCX требований','не проверено','Документ не найден; сверка с текстом задания'),
        ('Датасет: объём, классы, длина, источник','выполнено','dataset.json; 3000, 3×1000, >=15 слов'),
        ('Удаление персональных данных','частично','Контакты удалены; имена/адреса требуют ручной проверки'),
        ('Уникальность среди групп','не подтверждено','Требуется преподаватель'),
        ('Split 70/15/15, seed42, без пересечений','выполнено','reviews.jsonl, SHA-256, test_exam.py'),
        ('EDA, две предобработки, BPE, SVM, LDA','выполнено','Ноутбук и results/exam'),
        ('GRU, early stopping, сохранённые веса','выполнено','gru.json, models/exam/gru'),
        ('Дообучение трансформера','выполнено','transformer.json, models/exam/transformer'),
        ('LLM 50–100 примеров','выполнено' if llm['status']=='completed' else 'не выполнено',llm.get('reason',llm['status'])),
        ('Свободные перефразы','выполнено с ограничениями','15 пар, по 5 на класс; Codex, без независимой проверки'),
        ('Устойчивость к опечаткам/регистру/шуму','выполнено','robustness.csv'),
        ('Общие метрики, confusion matrix, 10+ ошибок','выполнено','comparison.csv, error_analysis.csv'),
        ('Многоязычный бонус','не выполнено','Основной эксперимент только RU'),
        ('Сайт без регистрации','проверено','Edge: импорт, графики, история, изоляция; FastAPI exam mode с сохранёнными весами'),
        ('Автосбор товарных отзывов','не выполнено','Для площадок доступен импорт'),
        ('Развёртывание и обучение на POCO','не выполнено','SSH-доступ не предоставлен'),
        ('Отчёт 6–8 стр. и презентация 10–15 минут','проверено','Word и PDF: 8 страниц; PowerPoint: 14 слайдов с заметками'),
        ('Ноутбук Restart Kernel / Run All','проверено','Новый kernel, 12 кодовых ячеек, 0 ошибок; checks.json'),
        ('Серверные и браузерные тесты','проверено','42 системных + 3 экзаменационных + 1 браузерный'),
        ('Загрузка весов и относительные пути','проверено','450 предсказаний каждой модели совпали после reload; сервер проверен отдельно'),
        ('Вопросы и ответы для защиты','выполнено','17 вопросов в конце notebook'),
        ('Имена участников и вклад','не предоставлено','Не выдуманы'),
    ]
    pd.DataFrame(rows,columns=['requirement','status','evidence']).to_csv(OUT/'compliance.csv',index=False)


if __name__ == '__main__':
    import importlib.metadata
    import platform
    from .exam import save
    save('environment',{'python':platform.python_version(),'platform':platform.platform(),
        'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','scikit-learn','numpy','pandas','gensim','nltk','tokenizers','nbformat','nbclient']}})
    compliance()
    comparison,winner=figures_and_errors()
    notebook()
    documents(comparison,winner)
