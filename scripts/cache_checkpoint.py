"""Кэш канонических снимков и признаков ResNet18"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.datasets import FundusDataset
from src.data.images import load_image, to_canonical
from src.data.splits import load_split_eyes
from src.models.backbones import get_backbone
from src.utils.device import get_device
from src.utils.paths import SPLITS_DIR, TRAIN_IMAGES_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="split_v2")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    eyes = load_split_eyes(args.split)
    metadata = {
        "size": args.size,
        "split_sha256": hashlib.sha256(
            (SPLITS_DIR / f"{args.split}.csv").read_bytes()
        ).hexdigest(),
        "preprocessing_sha256": hashlib.sha256(
            Path("src/data/images.py").read_bytes()
        ).hexdigest(),
    }
    if (folder / "metadata.json").exists():
        if json.loads((folder / "metadata.json").read_text()) != metadata:
            raise ValueError("Кэш не соответствует разбиению или предобработке")
    else:
        images = np.lib.format.open_memmap(
            folder / "images.partial.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(eyes), args.size, args.size, 3),
        )
        for i, name in enumerate(tqdm(eyes.image, desc="Кэш снимков")):
            images[i] = to_canonical(load_image(TRAIN_IMAGES_DIR / name), args.size)
        images.flush()
        del images
        (folder / "images.partial.npy").replace(folder / "images.npy")
        eyes[["image", "patient_id", "eye"]].to_csv(folder / "index.csv", index=False)
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if (folder / "features.npy").exists():
        return
    backbone, dimensions = get_backbone()
    device = get_device()
    backbone.to(device).eval()
    dataset = FundusDataset(eyes, size=args.size, cache_dir=folder)
    features = np.lib.format.open_memmap(
        folder / "features.partial.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(eyes), dimensions),
    )
    offset = 0
    with torch.no_grad():
        for batch in tqdm(DataLoader(dataset, batch_size=64), desc="Кэш признаков"):
            values = backbone(batch["x"].to(device)).cpu().numpy()
            features[offset : offset + len(values)] = values
            offset += len(values)
    features.flush()
    del features
    (folder / "features.partial.npy").replace(folder / "features.npy")


if __name__ == "__main__":
    main()
