"""Load the project checkpoint once and render explanations in model coordinates."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from app.services.model import load_model
from src.data.datasets import fundus_tensor
from src.data.images import to_canonical
from src.data.labels import LABELS
from src.inference.grad_cam import GradCAM


@lru_cache(maxsize=1)
def load_explainer(path: Path, size: int) -> GradCAM:
    return GradCAM(load_model(path, size))


def explain_image(
    explainer: GradCAM, image: np.ndarray, size: int, label: str, overlay: bool
) -> tuple[bytes, float]:
    rgb = to_canonical(image, size)
    cam, probability = explainer(fundus_tensor(rgb), LABELS.index(label))
    if not np.isfinite(probability) or not torch.isfinite(cam).all():
        raise FloatingPointError("Non-finite Grad-CAM map or class probability")
    heatmap = (cam.numpy() * 255).round().astype(np.uint8)
    output = heatmap
    if overlay:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        colors = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)
        # Leave pixels with zero positive contribution unchanged.
        alpha = 0.6 * cam.numpy()[..., None]
        output = ((1 - alpha) * bgr + alpha * colors).round().astype(np.uint8)
    return cv2.imencode(".png", output)[1].tobytes(), probability
