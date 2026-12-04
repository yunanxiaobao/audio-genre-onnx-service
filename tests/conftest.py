"""Shared pytest fixtures: in-memory synthetic audio and deterministic fake classifier."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from audio_clf.config import Settings
from audio_clf.core.inference import GenrePrediction, PredictionOutput, ScoreMode
from audio_clf.main import create_app


def make_audio_bytes(
    *,
    duration_sec: float = 2.0,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.4,
    freq_hz: float = 440.0,
    audio_format: str = "WAV",
) -> bytes:
    """Synthesize an in-memory audio file (WAV/FLAC/OGG) without touching disk."""
    n_samples = int(round(sample_rate * duration_sec))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    wave = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    if channels == 2:
        wave = np.stack([wave, 0.8 * wave], axis=1)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format=audio_format)
    return buf.getvalue()


class FakeAudioClassifier:
    """Deterministic in-memory classifier that requires no ONNX file on disk."""

    def __init__(
        self,
        *,
        model_version: str = "fake-distilhubert-v1",
        score_mode: ScoreMode = "sigmoid",
        active_threshold: float = 0.20,
    ) -> None:
        self._model_version = model_version
        self._score_mode: ScoreMode = score_mode
        self._active_threshold = active_threshold
        self._ranked = [
            GenrePrediction(label="electronic", score=0.82),
            GenrePrediction(label="ambient", score=0.41),
            GenrePrediction(label="downtempo_chillout", score=0.25),
            GenrePrediction(label="techno", score=0.14),
            GenrePrediction(label="house", score=0.09),
            GenrePrediction(label="pop", score=0.05),
        ]

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def is_ready(self) -> bool:
        return True

    def predict(self, features: np.ndarray, top_k: int = 3) -> PredictionOutput:
        assert features.ndim == 2 and features.shape[0] == 1
        assert features.dtype == np.float32
        top = self._ranked[: min(top_k, len(self._ranked))]
        active = [p for p in self._ranked if p.score >= self._active_threshold]
        return PredictionOutput(
            predicted_label=top[0].label,
            confidence=top[0].score,
            top_k=top,
            active_labels=active,
            score_mode=self._score_mode,
            inference_time_ms=12.5,
            model_version=self._model_version,
        )


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Tight, fast settings suitable for automated unit/integration tests."""
    return Settings(
        model_path=tmp_path / "missing.onnx",
        labels_path=tmp_path / "missing_labels.json",
        model_version="fake-distilhubert-v1",
        sample_rate=16000,
        window_seconds=8.0,
        max_audio_seconds=10.0,
        max_upload_mb=1,
        min_rms_db=-40.0,
        log_level="WARNING",
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    """FastAPI TestClient backed by FakeAudioClassifier (no real model required)."""
    app = create_app(settings=test_settings, classifier=FakeAudioClassifier())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def degraded_client(test_settings: Settings) -> Iterator[TestClient]:
    """FastAPI TestClient started with a missing model file (503 degraded mode)."""
    app = create_app(settings=test_settings, classifier=None)
    with TestClient(app) as test_client:
        yield test_client
