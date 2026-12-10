"""Полный набор экспериментов, завершённые запуски используем повторно"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.training.checkpoint import AUGMENTATIONS
from src.training.provenance import experiment_fingerprint, verify_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 67])
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Нужны как минимум два различных seed")
    screening_seed = args.seeds[0]
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    plan = {
        "seeds": args.seeds,
        "fractions": [0.1, 0.25, 0.5, 1],
        "augmentations": list(AUGMENTATIONS),
        "finetune_epochs": 20,
        "finetune_patience": 5,
        "frozen_epochs": 100,
        "selection": f"seed {screening_seed} validation screen; selected augmentation repeated across seeds; test excluded",
        "split": "split_v2",
        "size": 224,
    }
    fingerprint = experiment_fingerprint(plan["split"])
    for config_path in root.glob("*/config.json"):
        if (config_path.parent / "metrics.json").exists():
            verify_fingerprint(json.loads(config_path.read_text()), fingerprint)
    plan_path = root / "plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if {key: value for key, value in previous.items() if key != "selection"} != {
            key: value for key, value in plan.items() if key != "selection"
        }:
            raise ValueError("План экспериментов изменился")
        plan = previous
    plan_path.write_text(json.dumps(plan, indent=2))
    cache = root / "cache"
    subprocess.run(
        [sys.executable, "-m", "scripts.cache_checkpoint", "--output", str(cache)],
        check=True,
    )

    def run(mode, seed=None, fraction=1, augmentation="none"):
        seed = screening_seed if seed is None else seed
        folder = root / f"{mode}-s{seed}-f{fraction:g}-{augmentation}"
        if (folder / "metrics.json").exists():
            config = json.loads((folder / "config.json").read_text())
            verify_fingerprint(config, fingerprint)
            expected = {
                "mode": mode,
                "seed": seed,
                "fraction": fraction,
                "augmentation": augmentation,
                "epochs": 100 if mode == "frozen" else 20,
                "patience": 10 if mode == "frozen" else 5,
                "lr": 0.001 if mode == "frozen" else 0.0001,
                "size": 224,
                "split": "split_v2",
            }
            if any(config[key] != value for key, value in expected.items()):
                raise ValueError(f"Параметры сохранённого запуска отличаются: {folder}")
            return folder
        if folder.exists():
            failed = root / "failed" / f"{folder.name}-{time.time_ns()}"
            failed.parent.mkdir(exist_ok=True)
            folder.rename(failed)
            previous_log = root / f"{folder.name}.log"
            if previous_log.exists():
                previous_log.replace(failed / "run.log")
        command = [
            sys.executable,
            "-m",
            "scripts.run_checkpoint",
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--fraction",
            str(fraction),
            "--augmentation",
            augmentation,
            "--epochs",
            "100" if mode == "frozen" else "20",
            "--patience",
            "10" if mode == "frozen" else "5",
            "--lr",
            ".001" if mode == "frozen" else ".0001",
            "--cache-dir",
            str(cache),
            "--output",
            str(folder),
        ]
        print("RUN", folder.name, flush=True)
        with (root / f"{folder.name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        return folder

    prior = run("prior")
    baseline = [run("frozen", seed) for seed in plan["seeds"]]
    neural = [run("finetune", seed) for seed in plan["seeds"]]
    for fraction in [0.1, 0.25, 0.5]:
        run("finetune", fraction=fraction)
    candidates = [run("finetune", augmentation=name) for name in AUGMENTATIONS]

    def score(folder):
        return json.loads((folder / "metrics.json").read_text())["val"]["pr_auc_macro"]

    winner = max(candidates, key=score)
    augmentation = json.loads((winner / "config.json").read_text())["augmentation"]
    selected = [
        run("finetune", seed, augmentation=augmentation) for seed in plan["seeds"]
    ]
    selection = {
        "augmentation": augmentation,
        "screening_seed": screening_seed,
        "validation_pr_auc": score(winner),
        "runs": [p.name for p in selected],
    }
    (root / "selection.json").write_text(json.dumps(selection, indent=2))
    final_runs = list(dict.fromkeys([prior, *baseline, *neural, *selected]))
    (root / "final_runs.json").write_text(
        json.dumps([p.name for p in final_runs], indent=2)
    )
    for folder in final_runs:
        metrics = json.loads((folder / "metrics.json").read_text())
        if "test" not in metrics:
            subprocess.run(
                [sys.executable, "-m", "scripts.evaluate_checkpoint", str(folder)],
                check=True,
            )
    (root / "complete.json").write_text(
        json.dumps(
            {
                "runs": [
                    p.name
                    for p in root.iterdir()
                    if p.is_dir() and (p / "metrics.json").exists()
                ],
                "final_runs": [p.name for p in final_runs],
            },
            indent=2,
        )
    )
    print("DONE", root, flush=True)


if __name__ == "__main__":
    main()
