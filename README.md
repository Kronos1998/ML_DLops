# ML_DLops --- предсказание стоимости жилья Airbnb

Репозиторий для семинаров и домашних заданий по ML/DLops.

## Описание проекта

Проект решает задачу регрессии: предсказание стоимости объявления Airbnb по табличным признакам. Реализованы чтение данных из S3, обучение Random Forest, предобработка с помощью sklearn Pipeline, сериализация модели и развёртывание API через Docker Compose.

## Структура проекта

``` text
ML_DLops/
├── notebooks/
│   ├── 01_read_data.ipynb
│   ├── 02_training.ipynb
│   └── 03_pipeline.ipynb
├── src/
│   ├── __init__.py
│   └── ml_pipeline.py
├── tests/
│   └── test_pipeline_smoke.py
├── train.py
├── api.py
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
```

## Источник данных

Данные Inside Airbnb хранятся в Yandex Object Storage.

  Параметр             Значение
  -------------------- -----------------------------------
  Endpoint             `https://storage.yandexcloud.net`
  Регион               `ru-central1`
  Bucket               `mlops26-course-bucket`
  Key                  `prepared/listings.csv`
  Целевая переменная   `price`

Данные загружаются напрямую через boto3. Предварительное скачивание для обучения не требуется. В первом семинаре предусмотрена возможность чтения локальной копии `data/train.csv` при недоступности S3.

## Настройка окружения

``` bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
python -m pip install -r requirements.txt
python -m ipykernel install --user --name mlops26 --display-name "Python (mlops26)"
```

Создайте `.env` на основе `.env.example` (не перезаписывайте существующий рабочий файл).

Linux / macOS:

``` bash
cp .env.example .env
```

Windows PowerShell:

``` powershell
Copy-Item .env.example .env
```

Заполните переменные окружения:

``` dotenv
AWS_ACCESS_KEY_ID=your_access_key_id
AWS_SECRET_ACCESS_KEY=your_secret_access_key
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
TARGET_COLUMN=price
```

Используйте актуальный ключ объекта S3. Реальные ключи доступа нельзя публиковать в Git. Для локального запуска ноутбуков и скриптов переменные должны быть загружены из `.env` через python-dotenv либо экспортированы в окружение. Для первого ноутбука необходимо использовать тот же способ вместо импорта `secretkeys.py`.

## Ноутбуки

  -----------------------------------------------------------------------------------------------------------------------
  Ноутбук                             Назначение
  ----------------------------------- -----------------------------------------------------------------------------------
  `notebooks/01_read_data.ipynb`      Чтение данных из S3 и проверка локальной копии

  `notebooks/02_training.ipynb`       Анализ данных, разделение train/test, обучение и оценка модели

  `notebooks/03_pipeline.ipynb`       Создание Pipeline, сохранение и загрузка модели, проверка совпадения предсказаний
  -----------------------------------------------------------------------------------------------------------------------

Запустите JupyterLab из корня репозитория:

``` bash
jupyter lab
```

Выберите ядро Python (mlops26) и выполните ячейки последовательно. Перед публикацией проверьте отсутствие секретов в коде и выводах ноутбуков.

## ML-пайплайн

Основная логика находится в `src/ml_pipeline.py`:

1.  Загрузка CSV из S3 и подготовка целевой переменной.
2.  Разделение данных на тренировочную и тестовую выборки.
3.  Предобработка числовых и категориальных признаков через ColumnTransformer.
4.  Обучение RandomForestRegressor в составе sklearn Pipeline.
5.  Оценка качества по MAE, RMSE и R².
6.  Сохранение обученного Pipeline через pickle и загрузка без повторного обучения.

Обучаемые преобразования внутри Pipeline настраиваются на тренировочной выборке.

## Запуск через Docker

Установите Docker с поддержкой Docker Compose. Запустите Docker Desktop, если используете его. Все команды выполняются из корня проекта после настройки `.env`.

``` bash
docker compose -p mlops up --build
```

Сервис `train` загружает данные из S3, обучает модель, сохраняет `/models/model.pkl` и `/models/metrics.json` в общий volume `model_data` и завершается с кодом 0. После успешного завершения обучения запускается сервис `api`, который загружает готовую модель из того же volume без повторного обучения.

В отдельном терминале проверьте состояние контейнеров:

``` bash
docker compose -p mlops ps -a
```

## Проверка API

-   Swagger UI: http://localhost:8000/docs
-   Проверка состояния: http://localhost:8000/health
-   Предсказание: `POST /predict`

Ожидаемый ответ `/health`:

``` json
{"status": "ok", "model_loaded": true}
```

Чтобы получить список признаков обученной модели:

``` bash
docker compose -p mlops exec api python -c "import pickle; p=pickle.load(open('/models/model.pkl','rb')); print(p.feature_names_in_.tolist())"
```

Чтобы сформировать пример запроса из реальных данных, выполните:

``` bash
docker compose -p mlops run --rm train python -c "import os,json; from src.ml_pipeline import load_data_from_s3,prepare_features; X,y=prepare_features(load_data_from_s3(),target_column=os.getenv('TARGET_COLUMN','price')); print(json.dumps(dict(instances=json.loads(X.head(1).to_json(orient='records')))))"
```

Скопируйте полученный JSON в Swagger UI: `POST /predict` → `Try it out` → `Execute`. Запрос должен содержать все признаки, ожидаемые моделью, без целевой переменной `price`.

Пример формата ответа (условное значение):

``` json
{"predictions": [127.53]}
```

Просмотр метрик:

``` bash
docker compose -p mlops exec api cat /models/metrics.json
```

## Тестирование

Smoke-тест проверяет обучение Pipeline на небольшом искусственном наборе данных, количество предсказаний и их совпадение до и после сериализации. Доступ к S3 для теста не требуется.

``` bash
python -m pytest -v
```

## Остановка проекта

``` bash
docker compose -p mlops down
```

Обученная модель и метрики сохраняются в Docker volume. Команда `docker compose -p mlops down -v` дополнительно удаляет volume и его содержимое.

## Безопасность и воспроизводимость

-   Не публикуйте `.env`, `secretkeys.py`, кеш Python и реальные ключи S3.
-   Локальные данные, виртуальные окружения и артефакты обучения исключаются через `.gitignore`.
-   `model.pkl` создаётся при обучении и не обязан храниться в Git.
-   Docker-образы содержат код и зависимости, а параметры S3 передаются извне.

## ДЗ2 — эксперименты, тесты, CI и анализ прогнозов

Установите обновлённые зависимости: `python -m pip install -r requirements.txt`.

- `notebooks/04_mlflow.ipynb`: два эксперимента на одном train/test split, MAE/RMSE/R², сохранение Pipeline и CSV прогнозов. Запустите все ячейки с рабочим `.env`. Результаты сравнения сохраните в ноутбуке перед коммитом. База MLflow и модели остаются локально.
- `tests/`: тесты чтения S3 через mock, подготовки, преобразований, сериализации и FastAPI. Запуск из корня: `python -m pytest -v`.
- `.github/workflows/tests.yml`: CI при push и pull_request, Python 3.11, без S3 и Docker.
- `app.py`: запуск `streamlit run app.py`. Загрузите `artifacts/predictions/baseline.csv` и `new.csv` после MLflow либо демонстрационные CSV из `examples/` (искусственные данные, не результаты обучения). Столбец `prediction`. Гистограмма с общими интервалами и boxplot сравнивают распределения. Изменение распределения само по себе не доказывает ухудшение качества.

Публикация: отдельные ветки `feature/tests`, `feature/ci`, `feature/mlflow`, `feature/streamlit`, каждая от обновлённой main, с PR и merge. Не публикуйте `.env`, модели и локальную базу MLflow.
