"""Проверка воспроизводимости сохранённых весов на реальных снимках"""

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
from src.training.checkpoint import classifier, patient_predictions
from src.training.trainer import predict
from src.utils.device import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    plan = json.loads((root / "plan.json").read_text())
    eyes = load_split_eyes(plan["split"])
    val = eyes[eyes.split == "val"]
    counts = val.groupby("patient_id").size()
    ids = [int(counts[counts == 1].index[0]), int(counts[counts == 2].index[0])]
    sample = val[val.patient_id.isin(ids)].reset_index(drop=True)
    cache = root / "cache"
    direct = FundusDataset(sample)
    cached = FundusDataset(sample, cache_dir=cache)
    for i in range(len(sample)):
        torch.testing.assert_close(direct[i]["x"], cached[i]["x"], rtol=0, atol=0)
    checked = []
    for name in json.loads((root / "final_runs.json").read_text()):
        folder = root / name
        config = json.loads((folder / "config.json").read_text())
        if config["mode"] == "prior":
            continue
        checkpoint = torch.load(
            folder / "model.pt", map_location="cpu", weights_only=True
        )
        if config["mode"] == "frozen":
            features = np.load(cache / "features.npy", mmap_mode="r")
            index = (
                pd.read_csv(cache / "index.csv")
                .reset_index()
                .set_index("image")["index"]
            )
            dataset = EmbeddingDataset(
                np.asarray(features[sample.image.map(index).to_numpy()]),
                sample[EYE_LABELS].to_numpy(),
            )
            model = torch.nn.Linear(features.shape[1], len(LABELS))
        else:
            dataset = cached
            model = classifier("finetune")
            initial_backbone = model[0].conv1.weight.detach().clone()
        model.load_state_dict(checkpoint["state_dict"])
        if config["mode"] == "finetune":
            assert not torch.equal(initial_backbone, model[0].conv1.weight.detach()), (
                name
            )
        _, predictions = patient_predictions(
            predict(model, DataLoader(dataset, batch_size=32), get_device()), sample
        )
        expected = pd.read_csv(
            folder / "val_predictions.csv",
            index_col="patient_id",
            converters={f"prob_{label}": float for label in LABELS},
        )
        error = float(
            np.abs(
                predictions.to_numpy()
                - expected.loc[
                    predictions.index, ["prob_" + c for c in LABELS]
                ].to_numpy()
            ).max()
        )
        np.testing.assert_allclose(
            predictions.to_numpy(),
            expected.loc[predictions.index, ["prob_" + c for c in LABELS]].to_numpy(),
            rtol=0.002,
            atol=0.0002,
            err_msg=name,
        )
        checked.append({"run": name, "max_absolute_error": error})
        print(name, "reload passed", error, flush=True)
    verification = json.loads((root / "verification.json").read_text())
    verification["status"] = "passed"
    verification["reload_checks"] = checked
    verification["sample_patient_ids"] = ids
    verification["image_cache_exact"] = True
    (root / "verification.json").write_text(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
