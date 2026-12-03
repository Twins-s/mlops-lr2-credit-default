"""Реестр моделей MLflow: регистрация кандидата и продвижение в champion.

    python -m src.registry register     # версия из последнего запуска -> challenger
    python -m src.registry promote      # challenger лучше champion -> меняем алиас
    python -m src.registry show         # текущее состояние алиасов

Алиас champion указывает на версию, которую использует пакетное предсказание;
challenger — на кандидата, который ещё не прошёл сравнение. Продвижение —
не ручное решение, а правило: кандидат становится champion, только если его
основная метрика (mlflow.primary_metric) лучше.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils import get_logger, load_params

log = get_logger("registry")

RUN_ID_FILE = Path("reports/run_id.txt")
MODEL_URI_FILE = Path("reports/model_uri.txt")
ALIASES = ("champion", "challenger")


def _client():
    from mlflow import MlflowClient

    return MlflowClient()


def _metric(client, version, name: str) -> float | None:
    run = client.get_run(version.run_id)
    return run.data.metrics.get(name)


def _by_alias(client, model_name: str, alias: str):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except Exception:  # алиас ещё не задан
        return None


def register(model_name: str) -> str:
    import mlflow

    if MODEL_URI_FILE.exists():
        model_uri = MODEL_URI_FILE.read_text(encoding="utf-8").strip()
    else:
        model_uri = f"runs:/{RUN_ID_FILE.read_text(encoding='utf-8').strip()}/model"
    version = mlflow.register_model(model_uri, model_name)
    _client().set_registered_model_alias(model_name, "challenger", version.version)
    log.info("зарегистрирована версия %s, алиас challenger", version.version)
    return version.version


def promote(model_name: str, metric: str, greater_is_better: bool = True) -> bool:
    client = _client()
    challenger = client.get_model_version_by_alias(model_name, "challenger")
    new_value = _metric(client, challenger, metric)
    champion = _by_alias(client, model_name, "champion")
    if champion is None:
        client.set_registered_model_alias(model_name, "champion", challenger.version)
        log.info(
            "champion не был задан: версия %s становится champion", challenger.version
        )
        return True
    if champion.version == challenger.version:
        log.info("challenger v%s уже champion", challenger.version)
        return False
    old_value = _metric(client, champion, metric)
    better = new_value > old_value if greater_is_better else new_value < old_value
    log.info(
        "%s: challenger v%s = %.4f, champion v%s = %.4f -> %s",
        metric,
        challenger.version,
        new_value,
        champion.version,
        old_value,
        "продвигаем" if better else "оставляем прежнего",
    )
    if better:
        client.set_registered_model_alias(model_name, "champion", challenger.version)
    return better


def describe(params: dict[str, str]) -> str:
    """Главные гиперпараметры запуска в одну строку."""
    if params.get("model") == "logistic_regression":
        return f"C={params.get('C')}"
    sizes = "/".join(
        params.get(k, "-") for k in ("n_estimators", "max_depth", "min_samples_leaf")
    )
    if "boosting" in params.get("model", ""):
        sizes += f", lr={float(params.get('learning_rate', 0)):.3g}"
    return sizes


def show(model_name: str, metric: str) -> list[dict]:
    """Состояние реестра: алиас, версия, модель, параметры, метрика."""
    client = _client()
    rows = []
    for alias in ALIASES:
        version = _by_alias(client, model_name, alias)
        if version is None:
            continue
        run = client.get_run(version.run_id)
        p = run.data.params
        rows.append(
            {
                "alias": alias,
                "version": version.version,
                "model": p.get("model"),
                "params": describe(p),
                metric: run.data.metrics.get(metric),
                "run_id": version.run_id,
            }
        )
    for row in rows:
        log.info("%s", row)
    return rows


def main() -> None:
    params = load_params()["mlflow"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "promote", "show"])
    parser.add_argument("--model-name", default=params["model_name"])
    parser.add_argument("--metric", default=params["primary_metric"])
    args = parser.parse_args()
    if args.action == "register":
        register(args.model_name)
    elif args.action == "promote":
        promote(args.model_name, args.metric)
    else:
        show(args.model_name, args.metric)


if __name__ == "__main__":
    main()
