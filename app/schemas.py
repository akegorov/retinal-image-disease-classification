"""Pydantic request and response models."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

MAX_INT = 2**31 - 1
Label = Literal["N", "D", "G", "C", "A", "H", "M", "O"]


class ModelInfo(BaseModel):
    name: str = Field(examples=["resnet18-finetune"])
    architecture: str = Field(examples=["ResNet18 (ImageNet), fine-tuned on ODIR-5K"])


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
    model: ModelInfo


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class UserCreate(BaseModel):
    username: str = Field(
        min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$", examples=["ann"]
    )
    password: SecretStr = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class ScoreOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    label: Label
    probability: float = Field(examples=[0.81])
    positive: bool = Field(description="The probability reaches the class threshold.")


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    model_name: str
    left_image: str | None = Field(
        description="Legacy filename. New predictions return null."
    )
    right_image: str | None = Field(
        description="Legacy filename. New predictions return null."
    )
    latency_ms: float = Field(
        description="Model loading, preprocessing, inference and aggregation in milliseconds."
    )
    scores: list[ScoreOut]


class HistoryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(20, ge=1, le=100)
    offset: int = Field(0, ge=0, le=MAX_INT)
    label: Label | None = Field(None, description="Only predictions with this class.")
    model: str | None = Field(
        None,
        max_length=64,
        pattern=r"^[\w.-]+$",
        description="Only predictions of this model.",
    )
    date_from: date | None = Field(None, description="First day, UTC.")
    date_to: date | None = Field(None, description="Last day, UTC, inclusive.")


class HistoryPage(BaseModel):
    total: int = Field(description="Predictions that pass the filters, on all pages.")
    limit: int
    offset: int
    items: list[PredictionOut]


class DeletedOut(BaseModel):
    deleted: int


class StatsOut(BaseModel):
    total_predictions: int
    mean_latency_ms: float | None = None
    p50_latency_ms: float | None = None
    p90_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    p99_latency_ms: float | None = None
