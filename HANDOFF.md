# Handoff — NLP final project

Обновлено 07.12.2026. Рабочий каталог C:\NLP. Секретов нет.

## Цель
Довести существующий FastAPI-проект до требований из пользовательского приложения Pasted text.txt, срок 16.12.2026. Не создавать новый сайт, не выдумывать обучение/метрики. Оригинал NLP Final Exam Requirements.docx не найден; запрошен у пользователя вместе с SSH POCO и именами участников. Ответ пока не поступил.

## Архитектура и исходное состояние
FastAPI + SQLite + worker, статические HTML/CSS/JS. Публичный интерфейс без регистрации, защищённый /api/status, импорт и YouTube Data API. Автоматический сбор товарных отзывов отсутствует. Активная прежняя Logistic Regression: models/20261201T005459Z. Старые GRU/BiLSTM/toxicity сохранены. Их результаты не годятся для нового сравнения: старый корпус содержит UCI IMDB и split отличается.

## Сделано в текущей задаче
- Исключён IMDB из будущих загрузок UCI; старые данные не удалены.
- Автоподготовка при старте сервера по умолчанию выключена. Явная команда python -m reviewai.prepare сохранена.
- Коммит faad54d: Separate explicit training from serving and exclude UCI IMDB. Push не выполнялся.
- Добавлены reviewai/exam.py, reviewai/exam_materials.py, requirements-exam.txt, tests/test_exam.py (пока не закоммичены и ещё не выполнены полностью).
- exam.py: RuReviews → 3000 отзывов 3×1000, 15–200 слов, контакты/дубликаты, split 2100/450/450 seed42; SVM 24 кандидата; BPE; Gensim LDA; GRU early stopping; multilingual DistilBERT; общий test/robustness/LLM subset90; безопасный .env.
- exam_materials.py: генератор notebook, графиков, DOCX/PDF и 14 слайдов; требует реальные результаты всех трёх моделей. Пока материалы НЕ собраны.
- README дополнен командами экзамена; .env.example содержит только пустые API-переменные. .env не менялся.

## Проверки
- До установки ML-зависимостей: tests/test_system.py — 40 passed, 2 skipped, одно deprecation warning.
- tests/test_browser.py — 1 passed (реальный Edge, временная БД).
- Python compileall и node --check прошли.
- .env не отслеживается и не встречается в git log; проверка типовых секретов в tracked-файлах совпадений не нашла (не гарантия полного аудита).
- OPENAI_API_KEY и YOUTUBE_API_KEY отсутствуют; значения не выводились.

## Среда и текущий процесс
Windows, Python3.10.11, RTX4050 6GB обнаружена nvidia-smi. Глобальный torch — CPU; в исходной .venv torch отсутствовал.
Сейчас выполняется установка requirements-exam.txt в .venv, tool exec session 73156. Обычный pip с progress bar зависал на нулевых файлах; эти две установки прерваны Ctrl-C. Повтор с --progress-bar off продвигается и уже устанавливает пакеты.
Следом установить CUDA torch==2.7.1 с https://download.pytorch.org/whl/cu128, обязательно --progress-bar off. Сетевые операции требуют require_escalated, auto-review их разрешает. Git commit тоже требует require_escalated, поскольку .git read-only в sandbox.

## Обучение/метрики
Актуально после продолжения: data, SVM, BPE, LDA, GRU завершены. Dataset SHA256 47523c9e9e832bc2da729eeb28a2aecdbd99d6bde71783aeef17b90c1fc09308; 3000 отзывов, средняя длина32.77, 2100/450/450. SVM test accuracy0.71778, macroF1 0.71721. GRU CPU torch2.14.1: 9 эпох, лучшая6, test accuracy0.60667, macroF1 0.60825. LDA5 тем, validation c_v(top10)=0.499006. BPE6000, word OOV7.82%, BPE UNK0.0045%. Все веса сохранены models/exam, результаты results/exam. Transformer ещё не дообучен. HF checkpoint полностью скачан .cache/huggingface. CUDA pip сейчас session30251; исходная .venv пока torch2.14.1+cpu. LLM not_run, ключ отсутствует. Notebook создан, но ещё НЕ исполнен; документы ещё не собраны. 15 полноценных перефразов добавлены results/exam/paraphrases.json; evaluate должен их использовать. Последний пользовательский коммит cf00ff0 включает предыдущие файлы; не откатывать.
Источники проверены вебом: RuReviews LICENSE Apache-2.0, DistilBERT multilingual model card Apache-2.0, 104 языка, 6 слоёв. Основной эксперимент только RU; многоязычный бонус пока не выполнен.

## Следующий конкретный шаг
1. Дождаться установки session 73156. Затем CUDA PyTorch в .venv (не в глобальный Python).
2. Запустить .venv/Scripts/python.exe -m reviewai.exam --stage data; исправить возможные ошибки; проверить tests/test_exam.py.
3. SVM, BPE, LDA, GRU, transformer. Transformer скачивает HF checkpoint; задавать HF_HOME=C:\NLP\.cache\huggingface и HF_HUB_DISABLE_PROGRESS_BARS=1. Не повторять готовые стадии без причины.
4. evaluate и llm; отсутствие API-ключа должно дать not_run, не фиктивные метрики.
5. Собрать материалы python -m reviewai.exam_materials. Исполнить ноутбук новым kernel через nbclient. Проверить 8 страниц PDF, открываемость DOCX/PPTX, визуально графики/слайды.
6. Улучшить свободные перефразы (сейчас лишь синонимы, явно partial), индивидуальные причины ошибок, интерпретации LDA по реальным словам. Если нет доступа к телефону/исходному DOCX, честно оставить external blockers.
7. Повторить необходимые тесты после установки torch и изменений, сохранить результаты, коммиты завершённых этапов. Обновить этот файл.

## Команды
.\.venv\Scripts\python.exe -m pip install --progress-bar off -r requirements-exam.txt
.\.venv\Scripts\python.exe -m pip install --progress-bar off torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m reviewai.exam --stage data
Стадии: data, svm, bpe, lda, gru, transformer, evaluate, llm.
.\.venv\Scripts\python.exe -m reviewai.exam_materials
.\.venv\Scripts\python.exe -m pytest -q tests/test_system.py tests/test_exam.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_browser.py
Сайт: RIA_AUTO_PREPARE=false; .\.venv\Scripts\python.exe run.py

## Не забыть
Не push. Не коммитить .env, data, models, .venv, .cache. Не публиковать неочищенные персональные данные. Текущий regex убирает контакты, но не гарантирует удаление имён/адресов. Отчёт честно описывает ограничение. Уникальность RuReviews подтвердить у преподавателя. Имена/вклад не выдумывать.
