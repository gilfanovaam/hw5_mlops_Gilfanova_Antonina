# HW5 MLOps: Iris + DVC + MLflow

Проект демонстрирует базовый MLOps-подход на датасете Iris:
версирование данных и пайплайна через DVC и логирование экспериментов
через MLflow.

## Структура проекта

- `data/raw/iris.csv` — сырые данные Iris (под управлением DVC).
- `data/processed/train.csv`, `data/processed/test.csv` — данные после сплита.
- `src/prepare.py` — подготовка данных и разбиение на train/test.
- `src/train.py` — обучение модели RandomForestClassifier + логирование в MLflow.
- `models/model.pkl` — обученная модель.
- `reports/metrics.json` — метрики качества.
- `dvc.yaml` — описание пайплайна (`prepare` → `train`).
- `dvc.lock` — зафиксированные версии артефактов и параметров.
- `params.yaml` — гиперпараметры пайплайна.
- `mlflow.db` — база MLflow Tracking (SQLite).

## Как запустить

```bash
# 1. Клонировать/получить проект и перейти в папку
cd hw5_mlops_iris

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Воспроизвести весь DVC-пайплайн
dvc repro
```

После этого в `data/processed/`, `models/` и `reports/` появятся все артефакты,
а в `mlflow.db` — информация об эксперименте `HW5 Iris`.

## MLflow UI

Чтобы посмотреть запуски и метрики в веб-интерфейсе MLflow:

```bash
cd hw5_mlops_iris
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```

После запуска UI открой в браузере адрес, который покажет среда
(локально это обычно http://localhost:5000, в Colab — ссылка вида .../proxy/5000/).

В интерфейсе MLflow можно увидеть:
- параметры модели (`n_estimators`, `max_depth`, `random_state`);
- значение метрики `accuracy`;
- сохранённую модель в разделе Artifacts.
