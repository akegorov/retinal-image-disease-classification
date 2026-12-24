"""Model weights and classification thresholds"""

import json
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError

import torch
from torch import nn

from src.data.labels import LABELS
from src.training.checkpoint import classifier

MODEL_ERRORS = (
    OSError,
    RuntimeError,
    KeyError,
    TypeError,
    ValueError,
    IndexError,
    EOFError,
    UnpicklingError,
)


@lru_cache(maxsize=1)
def load_model(path: Path, size: int) -> nn.Sequential:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("config"), dict
    ):
        raise TypeError("Missing model configuration")
    config = checkpoint["config"]
    if (
        config["mode"] != "finetune"
        or config["size"] != size
        or checkpoint["labels"] != LABELS
    ):
        raise ValueError("Incompatible checkpoint mode, input size or label order")
    model = classifier("finetune", pretrained=False)
    if not isinstance(model, nn.Sequential):
        raise TypeError("Expected sequential ResNet18")
    model.load_state_dict(checkpoint["state_dict"])
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values in checkpoint tensor {name}")
    return model.eval()


@lru_cache(maxsize=1)
def load_thresholds(path: Path) -> dict[str, float]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or set(values) != set(LABELS):
        raise ValueError("Expected exactly eight ODIR thresholds")
    for v in values.values():
        if type(v) not in (int, float) or not 0 <= v <= 1:
            raise ValueError("Invalid class threshold")
    return values
