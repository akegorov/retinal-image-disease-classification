"""Оценка сохранённого запуска без дообучения backbone модели"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.datasets import EYE_LABELS, EmbeddingDataset, FundusDataset
from src.data.labels import LABELS
from src.data.splits import load_split_eyes
from src.metrics.classification import compute_metrics
from src.training.checkpoint import classifier, patient_predictions, save_predictions
from src.training.trainer import predict
from src.utils.device import get_device


def evaluate(folder: Path, split: str):
    config = json.loads((folder / "config.json").read_text())
    eyes = load_split_eyes(config["split"])
    table = eyes[eyes.split == split].reset_index(drop=True)
    cache = Path(config["cache_dir"]) if config.get("cache_dir") else None
    if config["mode"] == "prior":
        train = pd.read_csv(folder / "train_eyes.csv")
        patients = eyes.merge(train, on=["patient_id", "eye"]).drop_duplicates(
            "patient_id"
        )
        prior = patients[LABELS].mean().to_numpy()
        truth = (
            table.drop_duplicates("patient_id")
            .set_index("patient_id")[LABELS]
            .sort_index()
        )
        probabilities = pd.DataFrame(
            np.tile(prior, (len(truth), 1)), index=truth.index, columns=LABELS
        )
    else:
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)[
            "state_dict"
        ]
        if config["mode"] == "frozen" and cache and config["augmentation"] == "none":
            features = np.load(cache / "features.npy", mmap_mode="r")
            index = (
                pd.read_csv(cache / "index.csv")
                .reset_index()
                .set_index("image")["index"]
            )
            dataset: EmbeddingDataset | FundusDataset = EmbeddingDataset(
                np.asarray(features[table.image.map(index).to_numpy()]),
                table[EYE_LABELS].to_numpy(),
            )
            model: torch.nn.Module = torch.nn.Linear(features.shape[1], len(LABELS))
        else:
            dataset = FundusDataset(table, size=config["size"], cache_dir=cache)
            model = classifier(config["mode"])
        model.load_state_dict(state)
        truth, probabilities = patient_predictions(
            predict(
                model,
                DataLoader(dataset, batch_size=config["batch_size"]),
                get_device(),
            ),
            table,
        )
    thresholds = json.loads((folder / "thresholds.json").read_text())
    metrics = compute_metrics(
        truth.to_numpy(),
        probabilities.to_numpy(),
        np.array([thresholds[c] for c in LABELS]),
    )
    save_predictions(folder, split, truth, probabilities)
    path = folder / "metrics.json"
    results = json.loads(path.read_text())
    results[split] = metrics
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(results, indent=2))
    temporary.replace(path)
    print(folder.name, split, metrics["pr_auc_macro"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    evaluate(args.folder, args.split)


if __name__ == "__main__":
    main()
