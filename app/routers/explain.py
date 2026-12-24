"""Single-eye explanation endpoint."""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Form, HTTPException, Response, UploadFile

from app.config import settings
from app.routers.images import read_image
from app.schemas import Label
from app.services.explain import explain_image, load_explainer
from app.services.model import MODEL_ERRORS

router = APIRouter(tags=["explain"])
logger = logging.getLogger(__name__)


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
    label: Annotated[Label, Form()],
    view: Annotated[Literal["overlay", "heatmap"], Form()] = "overlay",
) -> Response:
    """Return a PNG aligned with the cropped, padded and resized model input.

    The header is an eye-level probability. A class without positive
    activation produces a black heatmap. No prediction is saved.
    """
    image = read_image(file)
    try:
        explainer = load_explainer(settings.model_path, settings.image_size)
    except MODEL_ERRORS as exc:
        logger.exception("Could not load Grad-CAM checkpoint")
        raise HTTPException(
            503, "Model checkpoint unavailable or incompatible"
        ) from exc
    try:
        png, probability = explain_image(
            explainer, image, settings.image_size, label, view == "overlay"
        )
    except FloatingPointError as exc:
        logger.exception("Invalid Grad-CAM output")
        raise HTTPException(503, "Model produced an invalid explanation") from exc
    return Response(
        png,
        media_type="image/png",
        headers={"X-Class-Probability": str(probability), "Cache-Control": "no-store"},
    )
