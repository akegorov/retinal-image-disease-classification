import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth import ALGORITHM, create_access_token
from app.config import settings

USER = {"username": "ann", "password": "correct horse"}


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_register_login_and_me(client: TestClient) -> None:
    created = client.post("/auth/register", json=USER)
    assert created.status_code == 201
    assert set(created.json()) == {"id", "username", "created_at"}

    login = client.post("/auth/token", data=USER)
    assert login.status_code == 200
    assert login.json()["token_type"] == "bearer"

    me = client.get("/auth/me", headers=bearer(login.json()["access_token"]))
    assert me.status_code == 200
    assert me.json() == created.json()


def test_username_is_unique(client: TestClient) -> None:
    assert client.post("/auth/register", json=USER).status_code == 201
    assert client.post("/auth/register", json=USER).status_code == 409


@pytest.mark.parametrize(
    "change", [{"username": "a"}, {"username": "a b c"}, {"password": "short"}]
)
def test_register_validation(client: TestClient, change: dict[str, str]) -> None:
    assert client.post("/auth/register", json=USER | change).status_code == 422


@pytest.mark.parametrize("change", [{"username": "bob"}, {"password": "wrong one"}])
def test_wrong_credentials(client: TestClient, change: dict[str, str]) -> None:
    client.post("/auth/register", json=USER)
    assert client.post("/auth/token", data=USER | change).status_code == 401


def test_protected_route_rejects_bad_tokens(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_id = client.post("/auth/register", json=USER).json()["id"]
    assert client.get("/auth/me").status_code == 401

    forged = jwt.encode({"sub": str(user_id), "exp": 9999999999}, "x" * 32, ALGORITHM)
    no_expiry = jwt.encode(
        {"sub": str(user_id)}, settings.jwt_secret.get_secret_value(), ALGORITHM
    )
    unknown_user = create_access_token(user_id + 1)
    monkeypatch.setattr(settings, "access_token_minutes", -1)
    expired = create_access_token(user_id)
    for token in ["garbage", forged, no_expiry, unknown_user, expired]:
        response = client.get("/auth/me", headers=bearer(token))
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
