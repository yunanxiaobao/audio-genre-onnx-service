"""Optional contract test exercising the real ONNX model when local artifacts exist.

Automatically skipped in CI environments where large .onnx weights are not checked in.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from audio_clf.config import Settings
from audio_clf.core.inference import ONNXAudioClassifier
from audio_clf.main import create_app
from tests.conftest import make_audio_bytes

MODEL_PATH = Path("artifacts/model_int8.onnx")
LABELS_PATH = Path("artifacts/labels.json")
HAS_LOCAL_MODEL = MODEL_PATH.exists() and LABELS_PATH.exists()


@pytest.mark.skipif(
    not HAS_LOCAL_MODEL,
    reason="Real ONNX artifacts not present locally (expected in model-free CI).",
)
def test_real_onnx_end_to_end_contract() -> None:
    """Verify real audio decoding + soxr resampling + real ONNX INT8 inference."""
    valid_labels = set(json.loads(LABELS_PATH.read_text(encoding="utf-8")).values())
    assert len(valid_labels) == 29

    settings = Settings(
        model_path=MODEL_PATH,
        labels_path=LABELS_PATH,
        model_version="contract-check-int8",
        onnx_threads=2,
        log_level="WARNING",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert isinstance(app.state.classifier, ONNXAudioClassifier)
        assert app.state.classifier.num_labels == 29

        for filename, sr, ch, fmt in (
            ("stereo44k.wav", 44100, 2, "WAV"),
            ("mono16k.flac", 16000, 1, "FLAC"),
        ):
            payload = make_audio_bytes(
                duration_sec=2.5, sample_rate=sr, channels=ch, audio_format=fmt
            )
            resp = client.post(
                "/api/v1/predict?top_k=5",
                files={"file": (filename, payload, f"audio/{fmt.lower()}")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["predicted_label"] in valid_labels
            assert 0.0 <= body["confidence"] <= 1.0
            assert math.isfinite(body["confidence"])
            assert len(body["top_k"]) == 5
            assert all(item["label"] in valid_labels for item in body["top_k"])
            assert body["inference_time_ms"] > 0.0
