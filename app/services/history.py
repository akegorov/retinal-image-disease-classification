"""Reading and deleting saved predictions."""

from datetime import UTC, datetime, time

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Prediction, PredictionScore
from app.schemas import HistoryPage, HistoryQuery, PredictionOut, StatsOut


async def find_predictions(
    db: AsyncSession, query: HistoryQuery, user_id: int
) -> HistoryPage:
    """One page of the predictions that pass the filters, newest first."""
    conditions = [Prediction.user_id == user_id]
    if query.label:
        conditions.append(
            Prediction.scores.any(
                (PredictionScore.label == query.label) & PredictionScore.positive
            )
        )
    if query.model:
        conditions.append(Prediction.model_name == query.model)
    if query.date_from:
        start = datetime.combine(query.date_from, time.min, UTC)
        conditions.append(Prediction.created_at >= start)
    if query.date_to:
        end = datetime.combine(query.date_to, time.max, UTC)
        conditions.append(Prediction.created_at <= end)

    total = await db.scalar(
        select(func.count()).select_from(Prediction).where(*conditions)
    )
    predictions = await db.scalars(
        select(Prediction)
        .where(*conditions)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .limit(query.limit)
        .offset(query.offset)
    )
    return HistoryPage(
        total=total or 0,
        limit=query.limit,
        offset=query.offset,
        items=[PredictionOut.model_validate(p) for p in predictions],
    )


async def delete_predictions(db: AsyncSession, user_id: int) -> int:
    """Delete the predictions made by a user, return how many there were."""
    deleted = await db.scalars(
        delete(Prediction)
        .where(Prediction.user_id == user_id)
        .returning(Prediction.id)
        .execution_options(synchronize_session=False)
    )
    count = len(deleted.all())
    await db.commit()
    return count


async def prediction_stats(db: AsyncSession, user_id: int) -> StatsOut:
    times = (
        await db.scalars(
            select(Prediction.latency_ms).where(Prediction.user_id == user_id)
        )
    ).all()
    if not times:
        return StatsOut(total_predictions=0)
    p50, p90, p95, p99 = np.percentile(times, [50, 90, 95, 99])
    return StatsOut(
        total_predictions=len(times),
        mean_latency_ms=float(np.mean(times)),
        p50_latency_ms=p50,
        p90_latency_ms=p90,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
    )
