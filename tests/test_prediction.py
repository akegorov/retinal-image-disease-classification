"""Prediction API tests"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

from app.config import settings
from app.services.model import load_thresholds
from src.data.labels import LABELS


def login(client: TestClient, name: str) -> dict[str, str]:
    data = {"username": name, "password": "test-password"}
    assert client.post("/auth/register", json=data).status_code == 201
    token = client.post("/auth/token", data=data).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def photo(value: int) -> tuple[str, bytes, str]:
    image = np.full((50, 80, 3), value, dtype=np.uint8)
    return "private.png", cv2.imencode(".png", image)[1].tobytes(), "image/png"


class PairModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape == (2, 3, 224, 224)
        assert x[0].mean() < x[1].mean()
        probabilities = torch.tensor([[0.8, 0.3, 0.6], [0.2, 0.7, 0.1]])
        return torch.logit(torch.cat([probabilities, torch.full((2, 5), 0.5)], dim=1))


def test_prediction_lifecycle(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ann = login(client, "ann")
    bob = login(client, "bob")
    monkeypatch.setattr(settings, "model_path", tmp_path / "model.pt")
    thresholds = dict.fromkeys(LABELS, 0.5)
    thresholds.update(N=0.15, D=0.75)
    (tmp_path / "thresholds.json").write_text(json.dumps(thresholds))
    monkeypatch.setattr(
        "app.services.prediction.load_model", lambda path, size: PairModel()
    )
    files = {"left": photo(40), "right": photo(175)}
    assert client.post("/forward", files=files).status_code == 401
    response = client.post("/forward", headers=ann, files=files)
    assert response.status_code == 200
    prediction = response.json()
    scores = prediction["scores"]
    assert [s["label"] for s in scores] == LABELS
    assert [s["probability"] for s in scores] == pytest.approx(
        [0.2, 0.7, 0.6] + [0.5] * 5
    )
    assert [s["positive"] for s in scores] == [True, False, True] + [True] * 5
    assert prediction["latency_ms"] > 0
    assert "private.png" not in response.text
    path = f"/history/{prediction['id']}"
    assert client.get(path, headers=ann).json() == prediction
    assert client.get("/history?label=D", headers=ann).json()["total"] == 0
    assert client.get("/history?label=G", headers=ann).json()["total"] == 1
    assert (
        client.get("/stats", headers=ann).json()["p95_latency_ms"]
        == prediction["latency_ms"]
    )
    assert client.get(path, headers=bob).status_code == 404
    assert client.get("/history", headers=bob).json()["total"] == 0
    assert client.get("/stats", headers=bob).json()["total_predictions"] == 0
    assert client.delete("/history", headers=bob).json() == {"deleted": 0}
    assert client.delete("/history", headers=ann).json() == {"deleted": 1}
    assert client.get(path, headers=ann).status_code == 404
    stats = client.get("/stats", headers=ann).json()
    assert stats.pop("total_predictions") == 0
    assert all(x is None for x in stats.values())


def test_invalid_requests_leave_no_history(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    user = login(client, "ann")
    monkeypatch.setattr(settings, "model_path", tmp_path / "missing.pt")
    pair = {"left": photo(40), "right": photo(175)}
    assert (
        client.post("/forward", headers=user, files={"left": photo(40)}).status_code
        == 422
    )
    assert (
        client.post(
            "/forward",
            headers=user,
            files={**pair, "right": ("x.jpg", b"garbage", "image/jpeg")},
        ).status_code
        == 400
    )
    assert client.post("/forward", headers=user, files=pair).status_code == 503
    monkeypatch.setattr("app.routers.images.MAX_BYTES", 10)
    assert client.post("/forward", headers=user, files=pair).status_code == 413
    assert client.get("/history", headers=user).json()["total"] == 0


@pytest.mark.parametrize("value", [-1, 1.1, True, "0.2", float("nan")])
def test_thresholds_must_be_probabilities(tmp_path: Path, value: object) -> None:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(dict.fromkeys(LABELS, value)))
    with pytest.raises(ValueError):
        load_thresholds(path)


def test_swagger_contract(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "multipart/form-data" in paths["/forward"]["post"]["requestBody"]["content"]
    for route in ("/history", "/history/{prediction_id}", "/stats", "/forward"):
        for op in paths[route].values():
            assert op["security"] and "401" in op["responses"]
