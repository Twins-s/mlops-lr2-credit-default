"""Работа с MLflow. Трекинг включается только при заданном MLFLOW_TRACKING_URI.

В ЛР1 переменная не задана и этапы работают без трекинга. Начиная с ЛР2 она
указывает на сервер MLflow. DagsHub закрыл регистрацию, поэтому сервером служит
собственный `mlflow server` (SQLite + каталог артефактов); код от этого не
зависит — меняется только адрес.

Жизненный цикл запуска: этап train открывает запуск, пишет параметры и модель
и сохраняет run_id в reports/run_id.txt; этап evaluate — другой процесс —
открывает тот же запуск по run_id и дописывает метрики.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

RUN_ID_FILE = Path("reports/run_id.txt")
MODEL_URI_FILE = Path("reports/model_uri.txt")
DATA_META = Path("data/raw/credit.csv.dvc")


def enabled() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def run_tags() -> dict[str, str]:
    """Связь запуска с версией кода и данных: коммит Git и хеш данных DVC."""
    tags: dict[str, str] = {}
    try:
        tags["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    if DATA_META.exists():
        meta = yaml.safe_load(DATA_META.read_text(encoding="utf-8"))
        tags["data_md5"] = meta["outs"][0]["md5"]
    return tags


def run_name(params: dict[str, Any]) -> str:
    """Короткое имя запуска: модель и её главные гиперпараметры."""
    model = params.get("model", "run")
    if model == "logistic_regression":
        return f"{model}-C{params.get('C')}"
    sizes = (params.get(k) for k in ("n_estimators", "max_depth", "min_samples_leaf"))
    return f"{model}-" + "/".join(str(v) for v in sizes)


def start_run(experiment: str, params: dict[str, Any]):
    """Открывает запуск, записывает параметры и сохраняет его идентификатор."""
    if not enabled():
        return None
    import mlflow

    mlflow.set_experiment(experiment)
    run = mlflow.start_run(run_name=run_name(params))
    mlflow.log_params(params)
    mlflow.set_tags(run_tags())
    _write(RUN_ID_FILE, run.info.run_id)
    return run


def log_metrics(metrics: dict[str, float]) -> None:
    """Дописывает метрики в запуск, открытый на этапе train."""
    if not enabled() or not RUN_ID_FILE.exists():
        return
    import mlflow

    run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)


def log_model(model, example) -> None:
    """Сохраняет модель вместе с сигнатурой входа и запоминает её адрес.

    Адрес модели нужен реестру: в MLflow 3 он выглядит как models:/m-…,
    в MLflow 2 — как runs:/<run_id>/model. Запись в файл избавляет от
    различий между версиями сервера.
    """
    if not enabled():
        return
    import cloudpickle
    import mlflow
    import pandas
    import sklearn
    from mlflow.models import infer_signature

    # Сигнатура: вход — таблица признаков, выход — вероятность дефолта.
    signature = infer_signature(example, model.predict_proba(example)[:, 1])
    # Окружение модели задаётся явно — по тому же принципу, что и lock-файл
    # проекта: тот, кто загрузит модель, получит те же версии библиотек.
    requirements = [
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pandas.__version__}",
        f"cloudpickle=={cloudpickle.__version__}",
    ]
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=signature,
        input_example=example.head(3),
        # Деревья решений MLflow по умолчанию сохраняет через skops и требует
        # явно перечислить доверенные типы; cloudpickle работает одинаково
        # на всех версиях сервера.
        serialization_format="cloudpickle",
        pip_requirements=requirements,
    )
    _write(MODEL_URI_FILE, info.model_uri)
    mlflow.end_run()
