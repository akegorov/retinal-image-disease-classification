"""Measure sensitivity to reviewed timestamp removal with a single-eye ResNet18 probe.

Run locally with the project's Python environment. Metrics and predictions are
saved in outputs/image_text_audit. A nearby equal-size mask acts as a control.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from audit_image_text import mask_known_stamp
from torch import nn
from torch.utils.data import DataLoader

from src.data.datasets import EYE_LABELS, IMAGENET_MEAN, IMAGENET_STD, EmbeddingDataset
from src.data.images import load_image, to_canonical
from src.data.labels import LABELS
from src.data.splits import load_split_eyes
from src.inference.aggregate import eyes_to_patient
from src.loggers.noop import NoOpLogger
from src.metrics.classification import compute_metrics, find_thresholds
from src.models.backbones import get_backbone
from src.training.trainer import fit
from src.utils.paths import PROJECT_ROOT, TRAIN_IMAGES_DIR
from src.utils.seed import make_generator, set_seed

OUTPUT = PROJECT_ROOT / "outputs" / "image_text_audit"
SEED = 42
BATCH_SIZE = 256


@torch.inference_mode()
def encode(backbone: nn.Module, images: list[np.ndarray]) -> np.ndarray:
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
    return backbone(batch.to(next(backbone.parameters()).device)).cpu().numpy()


def canonical(name: str) -> np.ndarray:
    return to_canonical(load_image(TRAIN_IMAGES_DIR / name), 224)


def features(backbone: nn.Module, eyes: pd.DataFrame) -> np.ndarray:
    batches = []
    names = eyes["image"].tolist()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(names), 64):
            batch = list(pool.map(canonical, names[start : start + 64]))
            batches.append(encode(backbone, batch))
            if start % 1024 == 0:
                print(f"Encoded {start + len(batch)}/{len(names)} images", flush=True)
    return np.concatenate(batches)


def variants(image: Path, regions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rgb = load_image(image)
    original = to_canonical(rgb, 224)
    mask = mask_known_stamp(rgb, regions)
    control = np.zeros_like(mask)
    for window, offset in [(slice(0, 112), 8), (slice(112, 224), -8)]:
        y, x = np.where(mask[window])
        control[y + window.start + offset, x] = 1
    if not mask.any() or control.sum() != mask.sum() or (control & mask).any():
        raise ValueError(f"Invalid timestamp or control mask for {image}")
    return (
        cv2.inpaint(original, mask, 2, cv2.INPAINT_TELEA),
        cv2.inpaint(original, control, 2, cv2.INPAINT_TELEA),
    )


def main() -> None:
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}, device {device}", flush=True)
    backbone, dim = get_backbone()
    backbone.to(device).eval()
    eyes = load_split_eyes("split_v2").reset_index(drop=True)
    splits = {
        name: eyes["split"].eq(name).to_numpy() for name in ("train", "val", "test")
    }
    x = features(backbone, eyes)
    truth = eyes[EYE_LABELS].to_numpy(dtype=np.float32)
    pos = truth[splits["train"]].sum(axis=0)
    weights = (splits["train"].sum() - pos) / np.maximum(pos, 1)

    def loader(split: str) -> DataLoader:
        selected = splits[split]
        return DataLoader(
            EmbeddingDataset(x[selected], truth[selected]),
            batch_size=BATCH_SIZE,
            shuffle=split == "train",
            generator=make_generator(SEED) if split == "train" else None,
        )

    set_seed(SEED)
    head = (
        fit(
            nn.Linear(dim, len(LABELS)),
            loader("train"),
            loader("val"),
            100,
            1e-3,
            device,
            NoOpLogger(),
            pos_weight=weights,
        )
        .cpu()
        .eval()
    )
    with torch.inference_mode():
        original = torch.sigmoid(head(torch.from_numpy(x))).numpy()

    review = pd.read_csv(PROJECT_ROOT / "reports" / "image_text_review.csv")
    review = review.loc[review["image_set"].eq("training")]
    masked, control = original.copy(), original.copy()
    affected = []
    for row in eyes.loc[~splits["train"]].itertuples():
        regions = review.loc[review["image"].eq(row.image)]
        if not regions["visible_at_224"].any():
            continue
        pair = variants(TRAIN_IMAGES_DIR / row.image, regions)
        with torch.inference_mode():
            masked[row.Index], control[row.Index] = torch.sigmoid(
                head(torch.from_numpy(encode(backbone, list(pair))))
            ).numpy()
        affected.append(row.Index)

    eye_thresholds = find_thresholds(truth[splits["val"]], original[splits["val"]])
    preds = []
    for i in affected:
        r = eyes.iloc[i]
        for j, label in enumerate(LABELS):
            preds.append(
                {
                    "patient_id": r.patient_id,
                    "image": r.image,
                    "split": r.split,
                    "label": label,
                    "eye_label": int(truth[i, j]),
                    "original": original[i, j],
                    "stamp_removed": masked[i, j],
                    "nearby_control": control[i, j],
                    "val_threshold": eye_thresholds[j],
                }
            )
    pd.DataFrame(preds).to_csv(OUTPUT / "stamp_prediction_pairs.csv", index=False)

    patients = eyes.drop_duplicates("patient_id").set_index("patient_id")
    patient_val = eyes_to_patient(original[splits["val"]], eyes.loc[splits["val"]])
    thresholds = find_thresholds(patients.loc[patient_val.index, LABELS], patient_val)
    metrics = []
    for split in ("val", "test"):
        included = splits[split]
        for name, scores in [
            ("original", original),
            ("stamp_removed", masked),
            ("nearby_control", control),
        ]:
            patient = eyes_to_patient(scores[included], eyes.loc[included])
            labels = patients.loc[patient.index, LABELS]
            report = compute_metrics(labels, patient, thresholds)
            metrics.append(
                {"split": split, "variant": name, "patients": len(patient), **report}
            )
    result = pd.DataFrame(metrics)
    result.to_csv(OUTPUT / "stamp_patient_metrics.csv", index=False)
    print(
        result[["split", "variant", "patients", "pr_auc_macro", "f1_macro"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
