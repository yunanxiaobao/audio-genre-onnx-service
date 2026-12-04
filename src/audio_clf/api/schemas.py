"""Pydantic request/response schemas and uniform error envelopes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None


class GenreScore(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    request_id: str
    filename: str
    duration_sec: float
    rms_db: float
    predicted_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_k: list[GenreScore]
    active_labels: list[GenreScore]
    score_mode: Literal["sigmoid", "softmax"]
    inference_time_ms: float
    model_version: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
