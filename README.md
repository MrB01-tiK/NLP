# Review Intelligence AI

Локальный сервис FastAPI для анализа отзывов, импорта CSV/JSON/TXT и публичных комментариев YouTube. SQLite WAL хранит очередь, результаты, историю и мониторинг. Веб-интерфейс на русском, Chart.js хранится локально. Платные AI API не используются.

## Быстрый запуск на Windows

Из `C:\NLP` в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Только если .env ещё нет:
.\.venv\Scripts\python.exe run.py --init
# Если models/active.txt ещё нет:
.\.venv\Scripts\python.exe -m reviewai.datasets
.\.venv\Scripts\python.exe -m reviewai.training
.\.venv\Scripts\python.exe run.py
```

Откройте http://127.0.0.1:8000 и введите значение `RIA_ADMIN_TOKEN` из локального `.env`. Ключ не выводится в журнал. Для YouTube задайте `YOUTUBE_API_KEY` в `.env` и перезапустите сервис. Нужен включённый YouTube Data API v3 в проекте Google Cloud. `.env` не передавайте в репозиторий. Значения окружения имеют приоритет над `.env`.

## Что работает и где есть ограничения

- YouTube: обычные видео, Shorts, youtu.be, завершённые трансляции; метаданные, пагинация комментариев **и всех доступных ответов**, ограничение объёма, повторы сетевых ошибок, локальный бюджет запросов. Полнота означает завершённый проход API, а не наличие всех существующих комментариев. Без ключа сообщается конкретная причина. Live API без настоящего ключа не проверяется.
- Kaspi, 2GIS, Google Maps, Wildberries, Ozon и Amazon распознаются, но автоматический сбор с них **не подключён**. Интерфейс объясняет ограничения и предлагает разрешённый экспорт. Скрытые API, обход авторизации, CAPTCHA и скрейпинг не используются. Произвольные URL не загружаются.
- Импорт до 10 MiB и 20 000 строк по умолчанию; UTF-8, CSV с `text`, JSON-массив строк/объектов, TXT по строкам. Необязательные поля: `rating`, `likes`, `date` / `published` в ISO 8601, `author`. Повторяющиеся нормализованные тексты импорта удаляются. На YouTube уникальность определяется ID комментария: одинаковые тексты разных авторов остаются отдельными мнениями.
- Анализ и сравнение фактических данных, отдельные реальные и прогнозные рейтинги, фильтры, интерактивные графики, примеры исходных текстов. Данные не заполняются демонстрационными отзывами.
- Тональность обучена на трёх языках, но качество ограничено корпусами. Язык определяется эвристически; смешанные и неизвестные тексты получают неопределённую тональность. Качество транслитерации и смешанных языков отдельно не измерено.
- Очень положительный/отрицательный класс выводится только при согласованном уверенном прогнозе крайних оценок 1/5. Смешанный класс — экспериментальное правило противоположной полярности аспектов. Это не самостоятельные обученные классы.
- **YouTube-домен не валидирован.** Основная тональность комментариев остаётся неопределённой. Английская модель GoEmotions даёт отдельно помеченную экспериментальную оценку; русские/казахские комментарии не классифицируются товарной моделью.
- Эмоции обучены на английском GoEmotions, метрики на его test сохраняются. Для русского/казахского эмоции не определяются. Отдельная модель токсичности обучается на RU/EN TextDetox и показывает оценку вероятности, не факт нарушения; перенос на отзывы/YouTube не проверен. Для казахского и смешанных текстов токсичность `null`, не вымышленный ноль. Сигналы вопросов, благодарности, жалоб, предложений, спама, оскорблений, агрессии и сарказма — явно обозначенные правила, не измеренные ML-оценки. Нецензурная лексика сама по себе не меняет тональность.
- Аспекты выделяются по словарю характеристик и анализируются по отдельным предложениям/частям с «но». Выводы имеют ссылки на реальные фрагменты и числа упоминаний; качество ABSA отдельно не оценено. Извлечение новых неизвестных характеристик и полноценная тематическая кластеризация ещё не реализованы.
- Мониторинг: 15/30 минут, 1/6/12/24 часа; пауза, запуск, удаление; обновление изменённых текстов, история, уведомления о росте негатива на 10 п.п. при обеих выборках от 20 текстов и о росте отрицательных упоминаний аспекта минимум на 5. Эти сигналы не являются статистическим доказательством изменения настроений.
- Telegram опционален: задайте обе переменные `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`. Передаются агрегированные изменения; отсутствие ключей не мешает уведомлениям в интерфейсе.

## Датасеты и воспроизводимое обучение

`python -m reviewai.datasets` скачивает только необходимые файлы, фиксирует URL и SHA-256 в `data/training/provenance.json`. При повторном запуске использует сохранённые файлы. Обучение работает офлайн после загрузки.

| Набор | Язык / домен | Лицензия и источник |
|---|---|---|
| RuReviews, Smetanin & Komarov (2019) | Русский; одежда и аксессуары; метки из оценок; выборка до 18 000 строк | [Apache-2.0, авторский репозиторий](https://github.com/sismetanin/rureviews) |
| Sentiment Labelled Sentences, Kotzias et al. (2015) | Английский; Amazon, IMDb, Yelp; бинарная тональность | [CC BY 4.0, UCI](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) |
| KazSAnDRA, Yeshpanov & Varol (2024) | Казахский; приложения, книги, карты, маркетплейсы; встречается смешение языков | [CC BY 4.0, авторский репозиторий](https://github.com/IS2AI/KazSAnDRA), [публикация](https://aclanthology.org/2024.lrec-main.844/) |
| GoEmotions, Demszky et al. (2020) | Английские Reddit-комментарии; отдельные модели эмоций и тональности | [Apache-2.0, Google Research](https://github.com/google-research/google-research/tree/master/goemotions) |
| TextDetox, Dementieva et al. (2024/2025) | Русская и английская части по 5000 текстов; разные социальные домены | [OpenRAIL++ согласно карточке авторов, с ограничениями использования и ссылками на оригинальные корпуса](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) |
| Multilingual Amazon Reviews Corpus | Исходно EN/JA/DE/FR/ZH/ES, без RU/KK | [Официальная раздача прекращена](https://registry.opendata.aws/amazon-reviews-ml/); не загружается |

Для KazSAnDRA используются `08_sc_train_rus`, `09_sc_valid`, `10_sc_test`: `rus` в имени означает **random undersampling**, не русский язык. Метки 0–4 преобразуются в 1–5. Обучение на оценках и анализ тональности — разные задачи: фактический рейтинг **никогда не передаётся во вход модели**. Прогноз рейтинга доступен только для казахских отзывов, поскольку у используемых RU/EN наборов нет исходной пятибалльной разметки.

Для RuReviews/UCI разделение 70/15/15 со стратификацией по языку и классу, seed 42. KazSAnDRA/GoEmotions сохраняют официальные разбиения. Нормализованные дубликаты и конфликтующие метки удаляются до обучения; при дубликате между официальными разбиениями приоритет test, затем validation. Проверяется отсутствие пересечений. Близкие перефразировки, общие авторы и товары могут оставаться: этих идентификаторов нет во всех используемых файлах.

Опечатка исходного RuReviews `neautral` нормализуется в `neutral` до разбиения. Обучение и загрузка артефакта проверяют допустимые классы, чтобы неизвестные метки не выпадали из статистики.

TF-IDF word/char обучается только на train. Logistic Regression и калиброванный Linear SVM сравниваются при C=0.5/2 на validation; победитель оценивается на test один раз. Сохраняются Accuracy, Precision, Recall, weighted F1, Macro F1, Confusion Matrix, метрики по языкам, время и RSS процесса. Это RSS в момент оценки, **не пиковая память обучения**. Английский тест бинарный; предсказания нейтрального класса учитываются как ошибки. Рейтинг на несбалансированном казахском test может иметь существенно меньший Macro F1, чем Accuracy.

Модели сохраняются в `models/<version>/`, контрольные суммы — в `manifest.json`, активная версия — `models/active.txt`. Новая версия активируется при перезапуске сервиса, а не посреди задачи. Артефакты joblib являются исполняемыми: загружать можно только собственные доверенные файлы; API загрузки произвольных моделей отсутствует. Автоматические предсказания не попадают в обучающую разметку.

Токсичность обучается отдельно: установите `pyarrow`, запустите `python -m reviewai.toxicity_training`. Загрузятся только две части TextDetox (около 650 КБ). Веса и метрики сохраняются в `models/toxicity-<version>/`, указатель — `models/toxicity.txt`. Веб-инференсу pyarrow не нужен. Разбиение 70/15/15 со стратификацией по языку/классу и удалением нормализованных дубликатов; Logistic Regression/SVM сравниваются по validation, test используется для оценки победителя. Добавление вспомогательной модели меняет полную версию анализа и инвалидирует старые результаты при следующем запуске задачи.

### Нейронные модели

```bash
.venv/bin/python -m pip install -r requirements-ml.txt
.venv/bin/python -m reviewai.neural_training --architectures gru bilstm --epochs 3 --threads 3
# Отдельно, на машине с достаточной памятью и временем:
.venv/bin/python -m reviewai.neural_training --architectures distilbert --epochs 3 --threads 3
.venv/bin/python -m reviewai.neural_training --architectures xlm-roberta --epochs 3 --threads 3
```

GRU/BiLSTM имеют обучаемые embedding, padding/masking, сохранение лучшей эпохи по validation, веса классов, clipping и сохранение весов. Transformers используют `distilbert-base-multilingual-cased` и `xlm-roberta-base`, ограничение 128 токенов, batch 8 и gradient checkpointing. Код удалённых репозиториев не исполняется. Тяжёлые checkpoint скачиваются только при явном запуске соответствующего режима. На сервере 7,3 ГБ обучение XLM-R может не поместиться: обучайте отдельно и не используйте swap как память модели. Нейронные benchmark-артефакты сохраняются отдельно и показываются в UI; веб-инференс использует выбранную лёгкую модель. Автоматическое переключение на нейронный runtime не реализовано. ONNX/INT8 не выполняются без доказательства необходимости и проверки качества.

## Linux: проверка, перенос, запуск 24/7

Удалённый сервер не считается проверенным или развёрнутым, пока не выполнены команды на самом сервере. Сначала замените `USER@HOST` реальным SSH-адресом:

```powershell
# Windows: архив исходников и обученных весов, без .env, локальной БД, окружения и корпусов.
tar -czf reviewai.tar.gz --exclude=__pycache__ reviewai static deploy run.py requirements.txt requirements-ml.txt requirements-dev.txt README.md .env.example tests models
scp reviewai.tar.gz USER@HOST:~/reviewai.tar.gz
ssh USER@HOST
```

На Linux с sudo (Debian/Ubuntu, systemd):

```bash
sudo mkdir -p /opt/review-intelligence
sudo tar -xzf "$HOME/reviewai.tar.gz" -C /opt/review-intelligence
cd /opt/review-intelligence
sh deploy/check-server.sh
# Проверьте вывод CPU, RAM, архитектуру, PID 1. Не переходите к systemd-командам,
# если скрипт сообщил, что systemd недоступен.
sudo apt-get update
sudo apt-get install -y python3 python3-venv
id reviewai >/dev/null 2>&1 || sudo useradd --system --home /opt/review-intelligence --shell /usr/sbin/nologin reviewai
sudo chown -R reviewai:reviewai /opt/review-intelligence
sudo -u reviewai python3 -m venv .venv
sudo -u reviewai .venv/bin/python -m pip install -r requirements.txt
sudo -u reviewai .venv/bin/python run.py --init
# Отредактируйте .env: YouTube API-ключ, новый RIA_ADMIN_TOKEN при необходимости.
sudo -u reviewai nano .env
sudo -u reviewai mkdir -p data
# Проверить переносимость обученных scikit-learn артефактов до запуска:
sudo -u reviewai .venv/bin/python -c 'from reviewai.config import Settings; from reviewai.nlp import Analyzer; s=Settings(); a=Analyzer(s.model_dir); print(a.version, a.error)'
sudo cp deploy/reviewai.service /etc/systemd/system/reviewai.service
sudo systemctl daemon-reload
sudo systemctl enable --now reviewai
curl --fail http://127.0.0.1:8000/healthz
sudo systemctl status reviewai --no-pager
sudo journalctl -u reviewai -n 50 --no-pager
sudo systemctl restart reviewai
curl --retry 10 --retry-connrefused --retry-delay 2 --fail http://127.0.0.1:8000/healthz
```

Для первого доступа без публичного порта: `ssh -L 8000:127.0.0.1:8000 USER@HOST` на ноутбуке, затем открыть `http://127.0.0.1:8000`. Это туннель доступа, а не зависимость фоновой работы сервера от ноутбука. После его закрытия сервер продолжает работать.

Для HTTPS установите Caddy по [официальной инструкции](https://caddyserver.com/docs/install), направьте A/AAAA вашего домена на сервер, разрешите входящие 80/443. В `deploy/Caddyfile` замените `{$RIA_DOMAIN}` реальным доменом, скопируйте файл в `/etc/caddy/Caddyfile`, выполните `sudo caddy validate --config /etc/caddy/Caddyfile`, затем `sudo systemctl reload caddy`. В `.env` задайте `RIA_SECURE_COOKIE=true` и перезапустите `reviewai`. Порт 8000 остаётся на loopback. API защищено авторизацией, включая статистику и административные функции; наружу без авторизации доступна только минимальная проверка `/healthz` и статическая оболочка входа. Используется один административный аккаунт, многопользовательское разграничение не реализовано.

### Без systemd / proot / Termux

Распакуйте проект в постоянный каталог домашней директории, выполните `sh deploy/check-server.sh`, создайте `.venv`, установите `requirements.txt`, создайте `.env`. Затем:

```bash
mkdir -p data
.venv/bin/python -m pip install supervisor
.venv/bin/supervisord -c deploy/supervisord.conf
.venv/bin/supervisorctl -c deploy/supervisord.conf status
.venv/bin/supervisorctl -c deploy/supervisord.conf restart reviewai
```

Supervisor перезапускает упавший процесс и работает после закрытия SSH. Для запуска после перезагрузки используйте механизм хоста: cron `@reboot` с абсолютными путями, init или Termux:Boot. В Termux потребуются wake lock и отключение оптимизации батареи для Termux; Android всё равно может остановить процессы. Абсолютную гарантию 24/7 внутри Android дать нельзя. CPU/память ограничиваются cgroup хоста, если он доступен; лимиты systemd в proot не действуют.

### Состояние, восстановление и хранение

Один процесс Uvicorn и один обработчик задач; не запускайте одновременно systemd и Supervisor для одной базы. Очередь транзакционная, одна активная задача на объект, lease 120 секунд с обновлением каждые 20 секунд. После аварийного завершения задача возобновится после истечения lease. Импорт и постановка задачи атомарны. Повторный сбор идемпотентен по source ID; анализируются новые, изменённые тексты и тексты с устаревшей версией модели.

По умолчанию максимум 50 активных задач, 20 000 комментариев на проход, пакет NLP 64, кеш 2048 текстов с TTL и очисткой. Квота — локальный счётчик зарезервированных вызовов UTC, не достоверный остаток квоты Google (она сбрасывается по Pacific time). При недоступном интернете уже импортированные данные анализируются офлайн; сетевые задания повторяются до 3 раз. Истёкшие API-данные, производные снимки и кеш очищаются; при частичном сборе предыдущие записи сохраняются только до TTL, это отражено в статистике. Полный обход удаляет исчезнувшие ID. Не переносите runtime-БД в учебные датасеты.

В `data/service.log` ротация 5 MiB × 3. Supervisor также ротирует stdout/stderr; systemd использует настройки journald хоста. Секреты не пишутся в HTTP access log. При остановке завершается ограниченный пакет и задача возвращается в очередь. Защита URL основана на том, что пользовательские URL никогда не загружаются: парсятся только известные домены и ID, затем выполняются фиксированные методы Google API с проверкой DNS и без redirects/proxy. Нет универсального загрузчика произвольных страниц. Все SQL-параметры пользовательского ввода связаны; интерфейс экранирует тексты и использует CSP.

## Проверки

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q tests/test_system.py
node --check static/app.js
# Браузерная проверка на Windows с установленным Microsoft Edge:
.venv/Scripts/python.exe -m pytest -q -s tests/test_browser.py
```

Транспортные unit-тесты используют явно обозначенные протокольные фикстуры в временной базе, не выдают их за настоящие отзывы. Сквозной тест использует реальные скачанные RU/KK/EN тексты и реальные обученные веса; без них соответствующие проверки пропускаются, а не объявляются успешными. Метрики качества — только из артефактов обучения. Live-доступ YouTube, фактический Linux/systemd restart и мобильный браузер требуют отдельных выполненных проверок.

Chart.js 4.4.8 распространяется под MIT, авторы Chart.js Contributors; лицензионный заголовок сохранён в `static/vendor/chart.umd.js`, полный текст — в `static/vendor/LICENSE.chartjs`.
#   N L P  
 