"""Один эксперимент. Запуск: python -m scripts.run_checkpoint --help"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.datasets import EYE_LABELS, EmbeddingDataset, FundusDataset
from src.data.labels import LABELS
from src.data.splits import load_split_eyes
from src.metrics.classification import compute_metrics, find_thresholds
from src.training.checkpoint import (
    AUGMENTATIONS,
    HistoryLogger,
    augmentation,
    classifier,
    patient_metrics,
    patient_predictions,
    save_predictions,
    training_subset,
)
from src.training.provenance import experiment_fingerprint
from src.training.trainer import fit, predict
from src.utils.device import get_device
from src.utils.environment import environment
from src.utils.paths import SPLITS_DIR
from src.utils.seed import make_generator, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["prior", "frozen", "finetune"], default="finetune"
    )
    parser.add_argument("--split", default="split_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=1)
    parser.add_argument("--augmentation", choices=AUGMENTATIONS, default="none")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--steps-per-epoch", type=int)

    args = parser.parse_args()
    if not 0 < args.fraction <= 1 or min(args.epochs, args.batch_size, args.size) <= 0:
        parser.error(
            "fraction must be in (0, 1]; epochs, batch-size and size must be positive"
        )
    if (
        (args.steps_per_epoch is not None and args.steps_per_epoch < 1)
        or args.workers < 0
        or args.lr <= 0
        or (args.patience is not None and args.patience < 1)
    ):
        parser.error("workers must be nonnegative and lr positive")
    set_seed(args.seed)
    eyes = load_split_eyes(args.split)
    train = training_subset(eyes[eyes.split == "train"], args.fraction, args.seed)
    val = eyes[eyes.split == "val"].reset_index(drop=True)
    test = eyes[eyes.split == "test"].reset_index(drop=True)
    if train.empty or val.empty:
        parser.error("training and validation sets must contain images")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["environment"] = environment()
    config["fingerprint"] = experiment_fingerprint(args.split)
    if args.cache_dir is not None:
        metadata = json.loads((args.cache_dir / "metadata.json").read_text())
        if (
            metadata["preprocessing_sha256"]
            != hashlib.sha256(Path("src/data/images.py").read_bytes()).hexdigest()
            or metadata["size"] != args.size
            or metadata["split_sha256"]
            != hashlib.sha256(
                (SPLITS_DIR / f"{args.split}.csv").read_bytes()
            ).hexdigest()
        ):
            parser.error("Кэш не соответствует размеру или разбиению")
        config["cache_metadata"] = metadata
    config["split_sha256"] = hashlib.sha256(
        (SPLITS_DIR / f"{args.split}.csv").read_bytes()
    ).hexdigest()
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    train[["patient_id", "eye"]].to_csv(args.output / "train_eyes.csv", index=False)

    features = None
    if (
        args.mode == "frozen"
        and args.cache_dir is not None
        and args.augmentation == "none"
    ):
        features = np.load(args.cache_dir / "features.npy", mmap_mode="r")
        feature_index = (
            pd.read_csv(args.cache_dir / "index.csv")
            .reset_index()
            .set_index("image")["index"]
        )

    def loader(table, training=False):
        transform = augmentation(args.augmentation, args.size) if training else None
        dataset = (
            EmbeddingDataset(
                np.asarray(features[table.image.map(feature_index).to_numpy()]),
                table[EYE_LABELS].to_numpy(),
            )
            if features is not None
            else FundusDataset(
                table, size=args.size, transform=transform, cache_dir=args.cache_dir
            )
        )
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=training,
            num_workers=args.workers,
            generator=make_generator(args.seed),
        )

    device = get_device()
    model = None
    prior = train.drop_duplicates("patient_id")[LABELS].mean().to_numpy()
    if args.mode != "prior":
        model = (
            torch.nn.Linear(features.shape[1], len(LABELS))
            if features is not None
            else classifier(args.mode)
        )
        positives = train[EYE_LABELS].sum().to_numpy()
        weights = (len(train) - positives) / np.maximum(positives, 1)
        with HistoryLogger(args.output) as logger:
            model = fit(
                model,
                loader(train, True),
                loader(val),
                args.epochs,
                args.lr,
                device,
                logger,
                pos_weight=weights,
                validation_metrics=lambda probs: patient_metrics(probs, val),
                patience=args.patience,
                steps_per_epoch=args.steps_per_epoch,
            )
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": config,
                "labels": LABELS,
            },
            args.output / "model.pt",
        )

    def predictions(table):
        if model is None:
            truth = (
                table.drop_duplicates("patient_id")
                .set_index("patient_id")[LABELS]
                .sort_index()
            )
            return truth, pd.DataFrame(
                np.tile(prior, (len(truth), 1)), index=truth.index, columns=LABELS
            )
        return patient_predictions(predict(model, loader(table), device), table)

    truth, probabilities = predictions(val)
    thresholds = find_thresholds(truth.to_numpy(), probabilities.to_numpy())
    (args.output / "thresholds.json").write_text(
        json.dumps(dict(zip(LABELS, thresholds.tolist())), indent=2)
    )
    results = {}
    validation = (truth, probabilities)
    for name, table in [("val", val)] + (
        [("test", test)] if args.evaluate_test else []
    ):
        truth, probabilities = validation if name == "val" else predictions(table)
        save_predictions(args.output, name, truth, probabilities)
        results[name] = compute_metrics(
            truth.to_numpy(), probabilities.to_numpy(), thresholds
        )
    metrics_path = args.output / "metrics.json"
    temporary = metrics_path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(results, indent=2))
    temporary.replace(metrics_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
