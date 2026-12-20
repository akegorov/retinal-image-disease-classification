"""Static description of the service and its model."""

from app.config import settings
from app.schemas import InfoResponse, ModelInfo

DESCRIPTION = (
    "Multilabel classification of eye diseases from fundus photos (ODIR-5K). "
    "The model takes the left and right eye images of a patient and returns "
    "the probability of each of the 8 classes."
)


def build_info() -> InfoResponse:
    return InfoResponse(
        name=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        model=ModelInfo(
            name=settings.model_name, architecture=settings.model_architecture
        ),
    )
