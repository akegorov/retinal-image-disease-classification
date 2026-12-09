import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.datasets import EmbeddingDataset, FundusDataset
from src.data.labels import LABELS
from src.training.checkpoint import (
    FrozenClassifier,
    HistoryLogger,
    save_predictions,
    training_subset,
)
from src.training.trainer import fit


class CheckpointTests(unittest.TestCase):
    def test_nested_patients_keep_both_eyes(self):
        table = pd.DataFrame(
            {"patient_id": np.repeat(np.arange(40), 2), "eye": ["left", "right"] * 40}
        )
        small = training_subset(table, 0.1, 42)
        large = training_subset(table.sample(frac=1, random_state=5), 0.25, 42)
        self.assertTrue(set(small.patient_id) <= set(large.patient_id))
        self.assertTrue((small.groupby("patient_id").size() == 2).all())

    def test_frozen_batchnorm_and_backbone(self):
        model = FrozenClassifier(nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3)), 3)
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        model.train()
        model(torch.ones(2, 4)).sum().backward()
        self.assertFalse(model.backbone.training)
        self.assertIsNotNone(model.head.weight.grad)
        self.assertTrue(
            all(
                torch.equal(v, model.backbone.state_dict()[k])
                for k, v in before.items()
            )
        )

    def test_probability_csv_roundtrip(self):
        values = np.random.default_rng(42).random((10, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            save_predictions(
                folder,
                "val",
                pd.DataFrame(np.zeros_like(values), columns=LABELS),
                pd.DataFrame(values, columns=LABELS),
            )
            loaded = pd.read_csv(
                folder / "val_predictions.csv",
                converters={f"prob_{label}": float for label in LABELS},
            )
            np.testing.assert_array_equal(
                values, loaded[["prob_" + c for c in LABELS]].to_numpy()
            )

    def test_cache_alignment_and_preprocessing(self):
        table = pd.DataFrame(
            {
                "patient_id": [2, 1],
                "eye": ["left", "right"],
                "image": ["b.jpg", "a.jpg"],
                **{"eye_" + c: [0, 1] for c in LABELS},
            }
        )
        images = np.stack(
            [
                np.full((8, 8, 3), 20, dtype=np.uint8),
                np.full((8, 8, 3), 200, dtype=np.uint8),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            np.save(folder / "images.npy", images)
            pd.DataFrame({"image": ["a.jpg", "b.jpg"]}).to_csv(
                folder / "index.csv", index=False
            )
            cached = FundusDataset(table, size=8, cache_dir=folder)
            with (
                patch("src.data.datasets.load_image", return_value=images[1]),
                patch("src.data.datasets.to_canonical", return_value=images[1]),
            ):
                direct = FundusDataset(table, size=8)
                torch.testing.assert_close(cached[0]["x"], direct[0]["x"])
            self.assertEqual(cached[0]["patient_id"], 2)
            self.assertEqual(cached[1]["labels"].sum(), 8)

    def test_validation_callback_controls_stopping(self):
        dataset = EmbeddingDataset(
            np.ones((4, 2), dtype=np.float32),
            np.tile([0, 1], (4, 4)).astype(np.float32),
        )
        loader = DataLoader(dataset, batch_size=2)
        scores = iter([0.8, 0.7])
        with tempfile.TemporaryDirectory() as directory:
            logger = HistoryLogger(Path(directory))
            model = fit(
                nn.Linear(2, 8),
                loader,
                loader,
                5,
                0.001,
                torch.device("cpu"),
                logger,
                patience=1,
                validation_metrics=lambda _: {
                    "pr_auc_macro": next(scores),
                    "roc_auc_macro": 0.5,
                },
            )
            self.assertEqual(len(logger.history), 2)
            self.assertTrue(torch.isfinite(model(torch.ones(1, 2))).all())
            import json

            self.assertEqual(
                json.loads((Path(directory) / "best_epoch.json").read_text())[
                    "best_epoch"
                ],
                1,
            )


if __name__ == "__main__":
    unittest.main()
