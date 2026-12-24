"""Service description and readiness check."""

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db import SessionDep
from app.schemas import HealthResponse, InfoResponse
from app.services.info import build_info

router = APIRouter(tags=["service"])


@router.get("/info", summary="Service and model description")
async def get_info() -> InfoResponse:
    return build_info()


@router.get(
    "/health",
    summary="Readiness check",
    responses={503: {"description": "The database is unavailable"}},
)
async def get_health(db: SessionDep) -> HealthResponse:
    try:
        await db.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError) as error:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable"
        ) from error
    return HealthResponse()
