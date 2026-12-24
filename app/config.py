"""Service settings from environment variables and an optional .env file."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.utils.paths import CHECKPOINTS_DIR


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/app"
    jwt_secret: SecretStr = Field(min_length=32)
    access_token_minutes: int = 30
    app_name: str = "Retinal Image Disease Classification"
    app_version: str = "0.1.0"
    model_name: str = "resnet18-finetune"
    model_architecture: str = "ResNet18 (ImageNet), fine-tuned on ODIR-5K"
    image_size: int = 224
    model_path: Path = CHECKPOINTS_DIR / "model.pt"


settings = Settings()
