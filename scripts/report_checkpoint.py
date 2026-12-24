"""Проверка результатов и выполнение отчётного ноутбука"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import torch
from jupyter_client import KernelManager
from nbclient import NotebookClient
from sklearn.metrics import multilabel_confusion_matrix

from src.data.labels import LABELS
from src.data.splits import load_split_eyes
from src.metrics.classification import compute_metrics
from src.utils.paths import PROJECT_ROOT, SPLITS_DIR


def read_predictions(folder, split):
    return pd.read_csv(
        folder / f"{split}_predictions.csv",
        index_col="patient_id",
        converters={f"prob_{label}": float for label in LABELS},
    )


def verify(root):
    plan = json.loads((root / "plan.json").read_text())
    split_name = plan["split"]
    eyes = load_split_eyes(split_name)
    expected_hash = hashlib.sha256(
        (SPLITS_DIR / f"{split_name}.csv").read_bytes()
    ).hexdigest()
    records = []
    for path in sorted(root.glob("*/metrics.json")):
        folder = path.parent
        config = json.loads((folder / "config.json").read_text())
        assert config["split_sha256"] == expected_hash, folder
        train = pd.read_csv(folder / "train_eyes.csv")
        allowed = eyes[eyes.split == "train"][["patient_id", "eye"]]
        assert len(
            train.merge(allowed, on=["patient_id", "eye"], validate="1:1")
        ) == len(train), folder
        assert len(train) == len(allowed[allowed.patient_id.isin(train.patient_id)]), (
            folder
        )
        thresholds = json.loads((folder / "thresholds.json").read_text())
        for split, stored in json.loads(path.read_text()).items():
            table = read_predictions(folder, split)
            truth = (
                eyes[eyes.split == split]
                .drop_duplicates("patient_id")
                .set_index("patient_id")[LABELS]
            )
            assert table.index.is_unique and set(table.index) == set(truth.index), (
                folder
            )
            observed = table[["true_" + c for c in LABELS]].to_numpy()
            np.testing.assert_array_equal(observed, truth.loc[table.index].to_numpy())
            probabilities = table[["prob_" + c for c in LABELS]].to_numpy()
            assert (
                np.isfinite(probabilities).all()
                and ((probabilities >= 0) & (probabilities <= 1)).all()
            )
            metrics = compute_metrics(
                observed, probabilities, np.array([thresholds[c] for c in LABELS])
            )
            for key, value in stored.items():
                np.testing.assert_allclose(
                    value,
                    metrics[key],
                    rtol=1e-6,
                    atol=1e-7,
                    err_msg=f"{folder}: {key}",
                )
            records.append(
                {
                    **{
                        k: config[k]
                        for k in ["mode", "seed", "fraction", "augmentation"]
                    },
                    "evaluation": split,
                    "run": folder.name,
                    "patients_train": train.patient_id.nunique(),
                    **stored,
                }
            )
        if config["mode"] != "prior":
            state = torch.load(
                folder / "model.pt", map_location="cpu", weights_only=True
            )
            assert all(
                torch.isfinite(tensor).all() for tensor in state["state_dict"].values()
            ), folder
            history = pd.read_csv(folder / "history.csv")
            best = json.loads((folder / "best_epoch.json").read_text())
            assert (
                int(history.loc[history.val_pr_auc_macro.idxmax(), "epoch"])
                == best["best_epoch"]
            ), folder
            assert len(history) <= config["epochs"], folder
            np.testing.assert_allclose(
                json.loads(path.read_text())["val"]["pr_auc_macro"],
                best["best_val_pr_auc_macro"],
                rtol=1e-6,
                atol=1e-7,
                err_msg=str(folder),
            )
    previous = set()
    for fraction in plan["fractions"]:
        cohort = pd.read_csv(
            root / f"finetune-s{plan['seeds'][0]}-f{fraction:g}-none" / "train_eyes.csv"
        )
        current = set(cohort.patient_id)
        assert previous <= current, "Подвыборки не вложены"
        previous = current
    results = pd.DataFrame(records)
    results.to_csv(root / "summary.csv", index=False)
    return results


def export_tables(root: Path, results: pd.DataFrame, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    eyes = load_split_eyes(plan["split"])
    results.to_csv(destination / "summary.csv", index=False)
    final = results[(results.evaluation == "test") & (results.fraction == 1)]
    final.groupby(["mode", "augmentation"]).pr_auc_macro.agg(
        ["count", "mean", "std"]
    ).to_csv(destination / "stability.csv")
    val = results[
        (results.evaluation == "val")
        & (results["mode"] == "finetune")
        & (results.seed == selection["screening_seed"])
    ]
    curve = val[val.augmentation == "none"].sort_values("fraction")
    curve[["fraction", "patients_train", "pr_auc_macro"]].to_csv(
        destination / "learning_curve.csv", index=False
    )
    support = []
    for row in curve.itertuples():
        cohort = pd.read_csv(root / row.run / "train_eyes.csv")
        patients = eyes.merge(cohort, on=["patient_id", "eye"]).drop_duplicates(
            "patient_id"
        )
        support.append(
            {
                "fraction": row.fraction,
                "patients": len(patients),
                **patients[LABELS].sum().to_dict(),
            }
        )
    pd.DataFrame(support).to_csv(destination / "class_support.csv", index=False)
    ablation = val[val.fraction == 1].sort_values("pr_auc_macro", ascending=False)
    ablation[["augmentation", "pr_auc_macro", *["pr_auc_" + c for c in LABELS]]].to_csv(
        destination / "augmentations.csv", index=False
    )
    final.groupby(["mode", "augmentation"])[["pr_auc_" + c for c in LABELS]].agg(
        ["mean", "std"]
    ).to_csv(destination / "per_class.csv")
    folder = root / selection["runs"][0]
    predictions = read_predictions(folder, "test")
    truth = predictions[["true_" + c for c in LABELS]].to_numpy()
    probabilities = predictions[["prob_" + c for c in LABELS]].to_numpy()
    thresholds = json.loads((folder / "thresholds.json").read_text())
    binary = probabilities >= np.array([thresholds[c] for c in LABELS])
    matrices = multilabel_confusion_matrix(truth, binary)
    pd.DataFrame(
        [matrix.ravel() for matrix in matrices],
        index=LABELS,
        columns=["TN", "FP", "FN", "TP"],
    ).to_csv(destination / "confusion.csv")
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    error = -(truth * np.log(clipped) + (1 - truth) * np.log(1 - clipped)).mean(axis=1)
    worst = (
        predictions.assign(error=error).sort_values("error", ascending=False).head(10)
    )
    worst.to_csv(destination / "worst_patients.csv", float_format="%.17g")
    examples = eyes[eyes.patient_id.isin(worst.index)][["patient_id", "eye", "image"]]
    examples.to_csv(destination / "error_images.csv", index=False)
    settings = json.loads((folder / "config.json").read_text())
    metadata = {
        "labels": LABELS,
        "seeds": plan["seeds"],
        "screening_seed": selection["screening_seed"],
        "selected_augmentation": selection["augmentation"],
        "representative_seed": settings["seed"],
        "thresholds": thresholds,
        "cohorts": {
            name: {"patients": int(table.patient_id.nunique()), "images": len(table)}
            for name, table in eyes.groupby("split")
        },
        "training": {
            key: settings[key]
            for key in ["size", "epochs", "patience", "lr", "batch_size"]
        },
    }
    (destination / "report.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )


def execute_notebook(path: Path, report_dir: Path) -> None:
    notebook = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name="python3")
    spec = manager.kernel_spec
    if spec is None:
        raise RuntimeError("Missing python3 kernel specification")
    spec.argv = [
        sys.executable,
        "-m",
        "ipykernel_launcher",
        "-f",
        "{connection_file}",
    ]
    client = NotebookClient(
        notebook,
        km=manager,
        timeout=300,
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    try:
        client.execute(env={**os.environ, "CHECKPOINT_REPORT_DIR": str(report_dir)})
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.write(notebook, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        "--runs",
        dest="output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--report-dir", type=Path, default=PROJECT_ROOT / "reports" / "checkpoint"
    )
    parser.add_argument("--notebook", type=Path, default=PROJECT_ROOT / "ML.ipynb")
    args = parser.parse_args()
    root = args.output.resolve()
    if not (root / "complete.json").exists():
        parser.error(f"Нет завершённого набора экспериментов: {root}")
    results = verify(root)
    export_tables(root, results, args.report_dir.resolve())
    execute_notebook(args.notebook.resolve(), args.report_dir.resolve())
    (root / "verification.json").write_text(
        json.dumps(
            {
                "runs": int(results.run.nunique()),
                "evaluations": len(results),
                "status": "artifacts_passed",
            },
            indent=2,
        )
    )
    subprocess.run(
        [sys.executable, "-m", "scripts.verify_checkpoint", "--output", str(root)],
        check=True,
    )
    print("Verified", results.run.nunique(), "runs")


if __name__ == "__main__":
    main()
