"""Service description and readiness check."""

from fastapi import APIRouter

from app.schemas import HealthResponse, InfoResponse
from app.services.info import build_info

router = APIRouter(tags=["service"])


@router.get("/info", summary="Service and model description")
async def get_info() -> InfoResponse:
    return build_info()


@router.get("/health", summary="Readiness check")
async def get_health() -> HealthResponse:
    return HealthResponse()
