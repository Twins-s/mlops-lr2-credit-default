"""Сравнение автологирования mlflow.sklearn.autolog() с ручным логированием.

Модель с параметрами из params.yaml обучается ещё раз с включённым
автологированием (отдельный эксперимент <experiment>-autolog). Затем
содержимое этого запуска сравнивается с ручным запуском пайплайна
(reports/run_id.txt): параметры, метрики, теги, артефакты.

    python scripts/autolog_compare.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import make_model  # noqa: E402
from src.utils import load_params  # noqa: E402

OUT = Path("reports/lr2_autolog_vs_manual.md")


def artifacts(client: MlflowClient, run_id: str, path: str = "") -> list[str]:
    found = []
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            found += artifacts(client, run_id, item.path)
        else:
            found.append(item.path)
    return found


def model_files(run) -> list[str]:
    """В MLflow 3 модель — отдельная сущность (LoggedModel), а не артефакт запуска."""
    models = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
        output_format="list",
    )
    files = []
    for model in models:
        local = mlflow.artifacts.download_artifacts(model.artifact_location)
        files += [
            f"{model.name}/{p.relative_to(local).as_posix()}"
            for p in Path(local).rglob("*")
            if p.is_file()
        ]
    return sorted(files)


def summary(client: MlflowClient, run_id: str) -> dict:
    run = client.get_run(run_id)
    user_tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}
    return {
        "params": sorted(run.data.params),
        "metrics": sorted(run.data.metrics),
        "tags": sorted(user_tags),
        "artifacts": sorted(artifacts(client, run_id)),
        "model_files": model_files(run),
    }


def main() -> None:
    params = load_params()
    target = params["data"]["target"]
    train = pd.read_csv("data/features/train.csv")
    test = pd.read_csv("data/features/test.csv")
    x_train, y_train = train.drop(columns=[target]), train[target]
    x_test, y_test = test.drop(columns=[target]), test[target]

    mlflow.set_experiment(params["mlflow"]["experiment"] + "-autolog")
    mlflow.sklearn.autolog(serialization_format="cloudpickle", log_input_examples=True)
    with mlflow.start_run(run_name="autolog") as run:
        model = make_model(params["train"]).fit(x_train, y_train)
        # Метрики на тесте autolog считает при вызове sklearn.metrics / score
        model.score(x_test, y_test)
    mlflow.sklearn.autolog(disable=True)

    client = MlflowClient()
    manual_id = Path("reports/run_id.txt").read_text(encoding="utf-8").strip()
    auto, manual = summary(client, run.info.run_id), summary(client, manual_id)

    lines = [
        "| Что записано | Ручное логирование | autolog |",
        "|---|---|---|",
    ]
    for key, title in [
        ("params", "Параметры"),
        ("metrics", "Метрики"),
        ("tags", "Теги"),
        ("artifacts", "Артефакты запуска"),
        ("model_files", "Файлы модели"),
    ]:
        lines.append(
            f"| {title} ({len(manual[key])} / {len(auto[key])}) | "
            f"{', '.join(manual[key]) or '—'} | {', '.join(auto[key]) or '—'} |"
        )
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"autolog run {run.info.run_id}, manual run {manual_id}")


if __name__ == "__main__":
    main()
