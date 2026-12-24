from datetime import UTC, datetime
from multiprocessing import get_context

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from app.auth import create_access_token
from app.config import settings
from app.main import app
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
                latency_ms=10 * day,
                scores=[
                    PredictionScore(label=k, probability=0.5, positive=k in positive)
                    for k in "NDH"
                ],
            )
        )
        db.flush()
    db.commit()
    return ann


@pytest.fixture
def owner(client: TestClient, user: User) -> TestClient:
    client.headers["Authorization"] = f"Bearer {create_access_token(user.id)}"
    return client


@pytest.mark.parametrize(
    ("query", "total", "ids"),
    [
        ("", 2, [2, 1]),
        ("offset=5", 2, []),
        ("label=D", 2, [2, 1]),
        ("label=G", 0, []),
        ("label=D&model=b", 1, [2]),
        ("date_from=2026-01-02", 1, [2]),
        ("date_from=2026-01-02&date_to=2026-01-02", 1, [2]),
    ],
)
def test_filters_and_pages(
    owner: TestClient, query: str, total: int, ids: list[int]
) -> None:
    page = owner.get(f"/history?{query}").json()
    assert page["total"] == total
    assert [item["id"] for item in page["items"]] == ids


def test_consecutive_pages(owner: TestClient) -> None:
    ids = []
    for offset in (0, 1):
        page = owner.get(f"/history?label=D&limit=1&offset={offset}").json()
        assert page["total"] == 2
        assert len(page["items"]) == 1
        ids.append(page["items"][0]["id"])
    assert ids == [2, 1]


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
def test_query_validation(owner: TestClient, query: str) -> None:
    assert owner.get(f"/history?{query}").status_code == 422


def test_one_prediction(owner: TestClient) -> None:
    prediction = owner.get("/history/2").json()
    assert prediction["model_name"] == "b"
    assert [s["label"] for s in prediction["scores"] if s["positive"]] == ["D", "H"]
    assert owner.get("/history/99").status_code == 404
    assert owner.get("/history/99999999999").status_code == 422


def test_delete_needs_token(client: TestClient, user: User) -> None:
    headers = {"Authorization": f"Bearer {create_access_token(user.id)}"}
    before = client.get("/history", headers=headers).json()
    assert before["total"] == 2
    for invalid in ({}, {"Authorization": "Bearer invalid"}):
        assert client.delete("/history", headers=invalid).status_code == 401
        assert client.get("/history", headers=headers).json() == before
    for path in ("/history", "/history/1", "/stats"):
        assert client.get(path).status_code == 401


def _check_empty_history(headers: dict[str, str]) -> None:
    with TestClient(app) as client:
        response = client.get("/history", headers=headers)
        assert response.status_code == 200
        assert response.json()["total"] == 0


def test_delete_removes_only_own_predictions(
    client: TestClient, db: Session, user: User
) -> None:
    headers = {"Authorization": f"Bearer {create_access_token(user.id)}"}
    assert client.delete("/history", headers=headers).json() == {"deleted": 2}
    assert client.get("/history", headers=headers).json()["total"] == 0
    assert db.get(Prediction, 3) is not None
    assert db.scalar(select(func.count()).select_from(PredictionScore)) == 3
    assert client.delete("/history", headers=headers).json() == {"deleted": 0}

    # Start a fresh API process against the same SQLite file.
    process = get_context("spawn").Process(target=_check_empty_history, args=(headers,))
    process.start()
    process.join()
    assert process.exitcode == 0


def test_stats_and_ownership(owner: TestClient) -> None:
    assert owner.get("/history/3").status_code == 404
    assert owner.get("/stats").json() == {
        "total_predictions": 2,
        "mean_latency_ms": 15,
        "p50_latency_ms": 15,
        "p90_latency_ms": 19,
        "p95_latency_ms": 19.5,
        "p99_latency_ms": 19.9,
    }
