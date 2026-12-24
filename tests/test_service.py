from fastapi.testclient import TestClient


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["model"]["name"]


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
