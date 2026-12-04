"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for the audio classification microservice."""

    model_config = SettingsConfigDict(
        env_prefix="AUDIO_CLF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_path: Path = Field(default=Path("artifacts/model_int8.onnx"))
    labels_path: Path = Field(default=Path("artifacts/labels.json"))
    model_version: str = Field(default="distilhubert-jamendo-29genre-int8-v1")

    onnx_threads: int = Field(default=2, ge=1, le=32)

    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    window_seconds: float = Field(default=8.0, gt=0.0, le=30.0)
    max_audio_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    max_upload_mb: int = Field(default=10, ge=1, le=100)
    min_rms_db: float = Field(default=-40.0, ge=-100.0, le=0.0)

    score_mode: Literal["sigmoid", "softmax"] = Field(default="sigmoid")
    active_threshold: float = Field(default=0.20, ge=0.0, le=1.0)

    log_level: str = Field(default="INFO")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
