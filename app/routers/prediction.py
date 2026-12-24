"""Prediction and statistics endpoints"""

import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.auth import CurrentUser
from app.db import SessionDep
from app.models import Prediction
from app.routers.images import read_image
from app.schemas import PredictionOut, StatsOut
from app.services.history import prediction_stats
from app.services.model import MODEL_ERRORS
from app.services.prediction import predict_pair, save_prediction

router = APIRouter(tags=["predictions"])
logger = logging.getLogger(__name__)


def process_uploads(left: UploadFile, right: UploadFile, user_id: int) -> Prediction:
    images = read_image(left), read_image(right)
    try:
        return predict_pair(*images, user_id)
    except MODEL_ERRORS as exc:
        logger.exception("Prediction failed")
        raise HTTPException(503, "Model or thresholds unavailable or invalid") from exc


@router.post(
    "/forward",
    summary="Predict eight patient labels and save the scores",
    response_model=PredictionOut,
    responses={
        400: {"description": "Invalid JPEG or PNG"},
        401: {"description": "No valid access token"},
        413: {"description": "Image exceeds 16 MiB or 20 megapixels"},
        503: {"description": "Model or thresholds unavailable or invalid"},
    },
)
async def forward(
    left: Annotated[UploadFile, File(description="Left eye, JPEG or PNG")],
    right: Annotated[
        UploadFile, File(description="Right eye of the same patient, JPEG or PNG")
    ],
    user: CurrentUser,
    db: SessionDep,
) -> Prediction:
    """Scores use the minimum for N (normal) and the maximum for each other label.
    Each positive flag uses its own validation threshold. Only the signed-in
    user can retrieve the result. No images or filenames are retained.
    """
    prediction = await run_in_threadpool(process_uploads, left, right, user.id)
    await save_prediction(db, prediction)
    return prediction


@router.get(
    "/stats",
    summary="Latency of your saved predictions",
    responses={401: {"description": "No valid access token"}},
)
async def stats(user: CurrentUser, db: SessionDep) -> StatsOut:
    """Count successful /forward calls still in your history. Quantiles use
    linear interpolation and are null when history is empty. Times exclude
    upload, image decoding, database writes and network overhead.
    """
    return await prediction_stats(db, user.id)
