"""History of predictions."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, status
from sqlalchemy import select

from app.auth import CurrentUser
from app.db import SessionDep
from app.models import Prediction
from app.schemas import (
    MAX_INT,
    DeletedOut,
    HistoryPage,
    HistoryQuery,
    PredictionOut,
)
from app.services.history import delete_predictions, find_predictions

router = APIRouter(
    prefix="/history",
    tags=["history"],
    responses={401: {"description": "No valid access token"}},
)


@router.get("", summary="Your saved predictions, newest first")
async def get_history(
    query: Annotated[HistoryQuery, Query()], db: SessionDep, user: CurrentUser
) -> HistoryPage:
    return await find_predictions(db, query, user.id)


@router.get(
    "/{prediction_id}",
    summary="One saved prediction",
    response_model=PredictionOut,
    responses={404: {"description": "No such prediction"}},
)
async def get_prediction(
    prediction_id: Annotated[int, Path(ge=1, le=MAX_INT)],
    db: SessionDep,
    user: CurrentUser,
) -> Prediction:
    prediction = await db.scalar(
        select(Prediction).where(
            Prediction.id == prediction_id, Prediction.user_id == user.id
        )
    )
    if prediction is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "prediction not found")
    return prediction


@router.delete(
    "",
    summary="Delete your own predictions",
    responses={401: {"description": "No valid access token"}},
)
async def delete_history(user: CurrentUser, db: SessionDep) -> DeletedOut:
    return DeletedOut(deleted=await delete_predictions(db, user.id))
