from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from app.auth import create_access_token
from app.config import settings
from app.models import Prediction, PredictionScore, User


@pytest.fixture
def db(client: TestClient):
    engine = create_engine(settings.database_url.replace("+aiosqlite", ""))
    with Session(engine) as session:
        yield session
    engine.dispose()


@pytest.fixture
def user(db: Session) -> User:
    """Ann owns predictions 1 (D, model a) and 2 (D and H, model b), 3 (N) has no owner."""
    ann = User(username="ann", hashed_password="x")
    db.add(ann)
    db.flush()
    rows = [(1, "a", "D", ann.id), (2, "b", "DH", ann.id), (3, "b", "N", None)]
    for day, model, positive, user_id in rows:
        db.add(
            Prediction(
                created_at=datetime(2026, 1, day, 23, 30, tzinfo=UTC),
                model_name=model,
                user_id=user_id,
                left_image="left.jpg",
                latency_ms=10,
                scores=[
                    PredictionScore(label=k, probability=0.5, positive=k in positive)
                    for k in "NDH"
                ],
            )
        )
        db.flush()
    db.commit()
    return ann


@pytest.mark.parametrize(
    ("query", "total", "ids"),
    [
        ("", 3, [3, 2, 1]),
        ("limit=1&offset=1", 3, [2]),
        ("offset=5", 3, []),
        ("label=D", 2, [2, 1]),
        ("label=G", 0, []),
        ("label=D&model=b", 1, [2]),
        ("date_from=2026-01-02", 2, [3, 2]),
        ("date_from=2026-01-02&date_to=2026-01-02", 1, [2]),
    ],
)
def test_filters_and_pages(
    client: TestClient, user: User, query: str, total: int, ids: list[int]
) -> None:
    page = client.get(f"/history?{query}").json()
    assert page["total"] == total
    assert [item["id"] for item in page["items"]] == ids


@pytest.mark.parametrize(
    "query",
    [
        "limit=0",
        "limit=101",
        "offset=-1",
        "label=X",
        "date_to=no",
        "lable=D",
        "model=%00",
    ],
)
def test_query_validation(client: TestClient, query: str) -> None:
    assert client.get(f"/history?{query}").status_code == 422


def test_one_prediction(client: TestClient, user: User) -> None:
    prediction = client.get("/history/2").json()
    assert prediction["model_name"] == "b"
    assert [s["label"] for s in prediction["scores"] if s["positive"]] == ["D", "H"]
    assert client.get("/history/99").status_code == 404
    assert client.get("/history/99999999999").status_code == 422


def test_delete_needs_token(client: TestClient, user: User) -> None:
    assert client.delete("/history").status_code == 401
    assert client.get("/history").json()["total"] == 3


def test_delete_removes_only_own_predictions(
    client: TestClient, db: Session, user: User
) -> None:
    headers = {"Authorization": f"Bearer {create_access_token(user.id)}"}
    assert client.delete("/history", headers=headers).json() == {"deleted": 2}
    assert [item["id"] for item in client.get("/history").json()["items"]] == [3]
    assert db.scalar(select(func.count()).select_from(PredictionScore)) == 3
    assert client.delete("/history", headers=headers).json() == {"deleted": 0}
