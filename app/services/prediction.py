"""Patient-level inference and prediction storage"""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Prediction, PredictionScore
from app.services.model import load_model, load_thresholds
from src.data.datasets import fundus_tensor
from src.data.images import to_canonical
from src.data.labels import LABELS
from src.inference.aggregate import eyes_to_patient


@torch.no_grad()
def predict_pair(left: np.ndarray, right: np.ndarray, user_id: int) -> Prediction:
    """Use the same transforms, eye aggregation and thresholds as evaluation."""
    started = perf_counter()
    path = settings.model_path
    size = settings.image_size
    model = load_model(path, size)
    thresholds = load_thresholds(path.with_name("thresholds.json"))
    batch = torch.stack(
        [fundus_tensor(to_canonical(img, size)) for img in (left, right)]
    )
    logits = model(batch)
    if logits.shape != (2, len(LABELS)) or not torch.isfinite(logits).all():
        raise ValueError("Invalid model output")
    pair = pd.DataFrame({"patient_id": [0, 0]})
    probabilities = eyes_to_patient(logits.sigmoid().numpy(), pair).iloc[0]
    scores = [
        PredictionScore(
            label=label,
            probability=float(probabilities[label]),
            positive=bool(probabilities[label] >= thresholds[label]),
        )
        for label in LABELS
    ]
    return Prediction(
        user_id=user_id,
        model_name=settings.model_name,
        scores=scores,
        latency_ms=(perf_counter() - started) * 1000,
    )


async def save_prediction(db: AsyncSession, prediction: Prediction) -> None:
    db.add(prediction)
    await db.commit()
