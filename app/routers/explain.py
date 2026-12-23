"""Single-eye explanation endpoint."""

import logging
from enum import Enum
from pickle import UnpicklingError
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, Form, HTTPException, Response, UploadFile
from PIL import Image

from app.config import settings
from app.services.explain import explain_image, load_explainer
from src.data.labels import LABELS

router = APIRouter(tags=["explain"])
logger = logging.getLogger(__name__)
EyeLabel = Enum("EyeLabel", {label: label for label in LABELS}, type=str)
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 20_000_000


def read_image(file: UploadFile) -> np.ndarray:
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 16 MiB")
    try:
        # Check dimensions before allocating the full image in OpenCV.
        with Image.open(file.file, formats=("JPEG", "PNG")) as header:
            if header.width * header.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 20 megapixels")
        file.file.seek(0)
        data = np.frombuffer(file.file.read(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds 20 megapixels") from exc
    except (OSError, ValueError, cv2.error) as exc:
        raise HTTPException(400, "Invalid JPEG or PNG image") from exc
    if image is None:
        raise HTTPException(400, "Invalid JPEG or PNG image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@router.post(
    "/explain",
    summary="Grad-CAM for one fundus image and one class",
    response_class=Response,
    responses={
        200: {
            "content": {"image/png": {}},
            "headers": {"X-Class-Probability": {"schema": {"type": "number"}}},
        },
        400: {"description": "Invalid JPEG or PNG"},
        413: {"description": "Image too large"},
        503: {"description": "Model unavailable"},
    },
)
def explain(
    file: UploadFile,
    label: Annotated[EyeLabel, Form()],
    view: Annotated[Literal["overlay", "heatmap"], Form()] = "overlay",
) -> Response:
    """Return a PNG aligned with the cropped, padded and resized model input."""
    image = read_image(file)
    try:
        explainer = load_explainer(settings.model_path, settings.image_size)
    except (
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        ValueError,
        EOFError,
        UnpicklingError,
    ) as exc:
        logger.exception("Could not load Grad-CAM checkpoint")
        raise HTTPException(
            503, "Model checkpoint unavailable or incompatible"
        ) from exc
    try:
        png, probability = explain_image(
            explainer, image, settings.image_size, label.value, view == "overlay"
        )
    except FloatingPointError as exc:
        logger.exception("Invalid Grad-CAM output")
        raise HTTPException(503, "Model produced an invalid explanation") from exc
    return Response(
        png,
        media_type="image/png",
        headers={"X-Class-Probability": str(probability), "Cache-Control": "no-store"},
    )
