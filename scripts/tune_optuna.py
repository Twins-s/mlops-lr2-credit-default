"""Подбор гиперпараметров Optuna с записью каждого испытания в MLflow.

Целевая функция — ROC AUC на 3-кратной стратифицированной кросс-валидации
по обучающей выборке (data/features/train.csv). Тест при подборе не
используется, иначе его оценка перестала бы быть честной. Каждое испытание —
отдельный вложенный запуск MLflow под родительским запуском исследования.

    python scripts/tune_optuna.py [--trials 25] [--model hist_gradient_boosting]

Лучшие параметры пишутся в reports/optuna_best.json; затем их проверяют
обычным прогоном пайплайна на тесте, как любой другой эксперимент.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import make_model  # noqa: E402
from src.utils import load_params  # noqa: E402

OUT = Path("reports/optuna_best.json")


def suggest(trial: optuna.Trial, model: str) -> dict:
    params = {
        "model": model,
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
    }
    if model == "gradient_boosting":
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--model", default="hist_gradient_boosting")
    args = parser.parse_args()

    params = load_params()
    target = params["data"]["target"]
    seed = int(params["train"]["seed"])
    frame = pd.read_csv("data/features/train.csv")
    x_train, y_train = frame.drop(columns=[target]), frame[target]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    mlflow.set_experiment(params["mlflow"]["experiment"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    with mlflow.start_run(run_name=f"optuna-{args.model}") as parent:
        mlflow.set_tags({"kind": "optuna-study", "cv_folds": "3"})

        def objective(trial: optuna.Trial) -> float:
            trial_params = {**params["train"], **suggest(trial, args.model)}
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.set_tag("kind", "optuna-trial")
                mlflow.log_params(suggest(trial, args.model))
                score = cross_val_score(
                    make_model(trial_params),
                    x_train,
                    y_train,
                    cv=folds,
                    scoring="roc_auc",
                ).mean()
                mlflow.log_metric("cv_roc_auc", score)
            print(f"испытание {trial.number:2d}: cv_roc_auc = {score:.4f}", flush=True)
            return score

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=args.trials)
        best = {"model": args.model, **study.best_params}
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_cv_roc_auc", study.best_value)

    OUT.write_text(
        json.dumps(
            {"cv_roc_auc": round(study.best_value, 4), "params": best},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"лучшее испытание: {study.best_value:.4f} {best}")
    print(f"родительский запуск: {parent.info.run_id}")


if __name__ == "__main__":
    main()
