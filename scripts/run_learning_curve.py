"""Кривая обучения при одинаковом числе шагов оптимизатора"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.data.splits import load_split_eyes
from src.training.provenance import experiment_fingerprint, verify_fingerprint
from src.utils.paths import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--split", default="split_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--report-dir", type=Path, default=PROJECT_ROOT / "reports/checkpoint"
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs и batch-size должны быть положительными")
    eyes = load_split_eyes(args.split)
    interval = math.ceil((eyes.split == "train").sum() / args.batch_size)
    fingerprint = experiment_fingerprint(args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for fraction in (0.1, 0.25, 0.5, 1):
        folder = args.output / f"finetune-s{args.seed}-f{fraction:g}-equal-steps"
        expected = {
            "mode": "finetune",
            "fraction": fraction,
            "seed": args.seed,
            "epochs": args.epochs,
            "steps_per_epoch": interval,
            "batch_size": args.batch_size,
            "patience": None,
            "augmentation": "none",
            "lr": 0.0001,
            "size": 224,
            "split": args.split,
        }
        if (folder / "metrics.json").exists():
            config = json.loads((folder / "config.json").read_text())
            verify_fingerprint(config, fingerprint)
            if any(config.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Параметры сохранённого запуска отличаются: {folder}")
        else:
            command = [
                sys.executable,
                "-m",
                "scripts.run_checkpoint",
                "--output",
                str(folder),
            ]
            for key in ("split", "seed", "epochs", "batch_size"):
                command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
            command += ["--fraction", str(fraction), "--steps-per-epoch", str(interval)]
            if args.cache_dir is not None:
                command += ["--cache-dir", str(args.cache_dir)]
            print("RUN", folder.name, flush=True)
            with (args.output / f"{folder.name}.log").open("w") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
        history = pd.read_csv(folder / "history.csv")
        assert history.optimizer_steps.tolist() == [
            interval * i for i in range(1, args.epochs + 1)
        ]
        best = json.loads((folder / "best_epoch.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())["val"]
        if not math.isclose(
            metrics["pr_auc_macro"], best["best_val_pr_auc_macro"], abs_tol=1e-7
        ):
            raise ValueError(f"Оценка не соответствует лучшей эпохе: {folder}")
        cohort = pd.read_csv(folder / "train_eyes.csv")
        records.append(
            {
                "fraction": fraction,
                "patients_train": cohort.patient_id.nunique(),
                "optimizer_steps": int(history.optimizer_steps.iloc[-1]),
                "validation_interval": interval,
                "best_step": best["best_epoch"] * interval,
                "pr_auc_macro": metrics["pr_auc_macro"],
            }
        )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(args.output / "learning_curve_steps.csv", index=False)
    table.to_csv(args.report_dir / "learning_curve_steps.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
