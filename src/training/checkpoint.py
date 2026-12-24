import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import transforms as T

from src.data.labels import LABELS
from src.inference.aggregate import eyes_to_patient
from src.loggers import ConsoleLogger
from src.metrics.classification import compute_metrics
from src.models.backbones import get_backbone

AUGMENTATIONS = (
    "none",
    "flip",
    "rotation",
    "crop",
    "brightness",
    "color",
    "blur",
    "noise",
    "all",
)


class GaussianNoise:
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return (image + torch.randn_like(image) * (10 / 255)).clamp(0, 1)


def augmentation(name: str, size: int):
    """Аугментации RGB-тензора до нормализации"""
    choices = {
        "flip": T.RandomHorizontalFlip(),
        "rotation": T.RandomRotation(15, fill=0),
        "crop": T.RandomResizedCrop(
            size, scale=(0.85, 1), ratio=(1, 1), antialias=True
        ),
        "brightness": T.ColorJitter(brightness=(0.75, 1.3), contrast=(0.75, 1.3)),
        "color": T.ColorJitter(saturation=(0.7, 1.3), hue=0.02),
        "blur": T.GaussianBlur(5, sigma=(0.1, 1)),
        "noise": GaussianNoise(),
    }
    if name == "none":
        return None
    return T.Compose(list(choices.values())) if name == "all" else choices[name]


def training_subset(eyes: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Вложенные подвыборки по пациентам с фиксированным seed"""
    ids = np.sort(eyes.patient_id.unique())
    ids = np.random.default_rng(seed).permutation(ids)
    chosen = ids[: max(1, math.ceil(len(ids) * fraction))]
    return eyes[eyes.patient_id.isin(chosen)].reset_index(drop=True)


class FrozenClassifier(nn.Module):
    """Фиксируем веса и статистики BatchNorm предобученной сети"""

    def __init__(self, backbone: nn.Module, dimensions: int):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.head = nn.Linear(dimensions, len(LABELS))

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return self.head(features)


def classifier(mode: str, *, pretrained: bool = True) -> nn.Module:
    backbone, dimensions = get_backbone(pretrained=pretrained)
    if mode == "frozen":
        return FrozenClassifier(backbone, dimensions)
    return nn.Sequential(backbone, nn.Linear(dimensions, len(LABELS)))


def patient_predictions(probabilities: np.ndarray, eyes: pd.DataFrame):
    predictions = eyes_to_patient(probabilities, eyes)
    truth = eyes.drop_duplicates("patient_id").set_index("patient_id")[LABELS]
    return truth.loc[predictions.index], predictions


def patient_metrics(probabilities: np.ndarray, eyes: pd.DataFrame):
    truth, predictions = patient_predictions(probabilities, eyes)
    return compute_metrics(truth.to_numpy(), predictions.to_numpy())


def save_predictions(folder: Path, split: str, truth, predictions):
    """Сохраняем точность вероятностей для сравнения с порогами"""
    table = predictions.add_prefix("prob_").join(truth.add_prefix("true_"))
    table.to_csv(folder / f"{split}_predictions.csv", float_format="%.17g")


class HistoryLogger(ConsoleLogger):
    def __init__(self, folder: Path):
        super().__init__(print_every=1)
        self.folder = folder
        self.history: list[dict[str, float]] = []

    def log_metrics(self, metrics, step=None, epoch=None):
        super().log_metrics(metrics, step, epoch)
        if epoch is not None:
            self.history.append({"epoch": epoch, **metrics})
            pd.DataFrame(self.history).to_csv(self.folder / "history.csv", index=False)
        else:
            (self.folder / "best_epoch.json").write_text(json.dumps(metrics, indent=2))
