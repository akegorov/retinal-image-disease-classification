"""Service settings from environment variables and an optional .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Retinal Image Disease Classification"
    app_version: str = "0.1.0"
    model_name: str = "resnet18-finetune"
    model_architecture: str = "ResNet18 (ImageNet), fine-tuned on ODIR-5K"
    image_size: int = 224


settings = Settings()
