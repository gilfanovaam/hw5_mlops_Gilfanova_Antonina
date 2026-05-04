from pathlib import Path
import json
import yaml

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

import mlflow
import mlflow.sklearn


def load_params(params_path: Path):
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params(Path("params.yaml"))
    train_params = params["train"]

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = train_df.drop(columns=["variety"])
    y_train = train_df["variety"]
    X_test = test_df.drop(columns=["variety"])
    y_test = test_df["variety"]

    # Настраиваем MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("HW5 Iris")

    with mlflow.start_run(run_name="rf_iris"):
        model = RandomForestClassifier(
            n_estimators=train_params["n_estimators"],
            max_depth=train_params["max_depth"],
            random_state=train_params["random_state"],
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # Логируем параметры и метрику в MLflow
        mlflow.log_params(train_params)
        mlflow.log_metric("accuracy", acc)

        # Сохраняем модель как файл
        Path("models").mkdir(exist_ok=True)
        Path("reports").mkdir(exist_ok=True)

        joblib.dump(model, "models/model.pkl")

        # Логируем модель в MLflow как артефакт
        mlflow.sklearn.log_model(model, "model")

        metrics = {"accuracy": acc}
        with open("reports/metrics.json", "w") as f:
            json.dump(metrics, f)


if __name__ == "__main__":
    main()
