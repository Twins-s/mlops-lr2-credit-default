"""Серия экспериментов: прогон пайплайна с разными параметрами модели.

Эксперимент — это `dvc repro -f` с изменённым разделом train в params.yaml;
код не меняется. Флаг -f обязателен: без него DVC пропустит этап train, если
такая конфигурация уже считалась, и новый запуск в MLflow не появится.

    python scripts/run_experiments.py [--grid experiments/lr2_grid.yaml]

Результат — reports/lr2_experiments.csv и .md. После серии params.yaml
и выходы пайплайна возвращаются к исходному состоянию.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from params_edit import set_section  # noqa: E402

PARAMS = Path("params.yaml")
RUN_ID = Path("reports/run_id.txt")
OUT_CSV = Path("reports/lr2_experiments.csv")
OUT_MD = Path("reports/lr2_experiments.md")
METRICS = ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]


def describe(train: dict) -> str:
    if train["model"] == "logistic_regression":
        return f"C={train['C']}, class_weight={train['class_weight']}"
    sizes = (train["n_estimators"], train["max_depth"], train["min_samples_leaf"])
    text = " / ".join(str(v) for v in sizes)
    if "boosting" in train["model"]:
        text += f", lr={train['learning_rate']}"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=Path("experiments/lr2_grid.yaml"))
    args = parser.parse_args()

    original_text = PARAMS.read_text(encoding="utf-8")
    base = yaml.safe_load(original_text)
    grid = yaml.safe_load(args.grid.read_text(encoding="utf-8"))
    rows = []
    try:
        for number, variant in enumerate(grid, start=1):
            params = copy.deepcopy(base)
            params["train"].update(variant)
            # Каждый вариант — от исходного файла: изменения не накапливаются,
            # комментарии params.yaml сохраняются.
            PARAMS.write_text(original_text, encoding="utf-8", newline="\n")
            set_section("train", variant)
            started = time.perf_counter()
            subprocess.run(["dvc", "repro", "-f"], check=True, capture_output=True)
            elapsed = time.perf_counter() - started
            metrics = json.loads(Path("reports/metrics.json").read_text())
            row = {
                "n": number,
                "model": params["train"]["model"],
                "params": describe(params["train"]),
                **{m: metrics[m] for m in METRICS},
                "time_s": round(elapsed),
                "run_id": RUN_ID.read_text().strip() if RUN_ID.exists() else "",
            }
            rows.append(row)
            print(row, flush=True)
    finally:
        # Возврат к исходной конфигурации: выходы берутся из кеша прогонов DVC.
        PARAMS.write_text(original_text, encoding="utf-8", newline="\n")
        subprocess.run(["dvc", "repro"], check=True, capture_output=True)

    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    header = ["№", "Модель", "Деревья / глубина / лист", *METRICS, "Время, с", "run_id"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    best = max(rows, key=lambda r: r["roc_auc"])
    for row in rows:
        cells = [str(v) for v in row.values()]
        cells[-1] = f"`{cells[-1][:8]}`"
        if row is best:
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"лучший по roc_auc: №{best['n']} {best['model']} {best['params']}")


if __name__ == "__main__":
    main()
