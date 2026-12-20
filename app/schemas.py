"""Pydantic request and response models."""

from typing import Literal

from pydantic import BaseModel, Field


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
