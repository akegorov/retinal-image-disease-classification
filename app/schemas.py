"""Pydantic request and response models."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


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
