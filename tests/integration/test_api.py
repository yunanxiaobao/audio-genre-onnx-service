"""Integration tests for FastAPI endpoints covering happy paths and defensive errors."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from audio_clf.config import Settings
from audio_clf.core.inference import PredictionOutput
from audio_clf.main import create_app
from tests.conftest import FakeAudioClassifier, make_audio_bytes


def test_health_ok_when_model_loaded(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "fake-distilhubert-v1",
    }
    assert "X-Request-ID" in resp.headers


def test_health_and_predict_return_503_when_model_missing(degraded_client: TestClient) -> None:
    health_resp = degraded_client.get("/health")
    assert health_resp.status_code == 503
    assert health_resp.json() == {
        "status": "degraded",
        "model_loaded": False,
        "model_version": None,
    }

    wav = make_audio_bytes(duration_sec=1.0)
    pred_resp = degraded_client.post(
        "/api/v1/predict",
        files={"file": ("clip.wav", wav, "audio/wav")},
    )
    assert pred_resp.status_code == 503
    body = pred_resp.json()
    assert body["error"]["code"] == "MODEL_NOT_READY"
    assert body["error"]["request_id"]


def test_predict_happy_path_wav_and_custom_request_id(client: TestClient) -> None:
    wav = make_audio_bytes(duration_sec=2.5, sample_rate=44100, channels=2)
    resp = client.post(
        "/api/v1/predict?top_k=4",
        files={"file": ("track.wav", wav, "audio/wav")},
        headers={"X-Request-ID": "req-test-123"},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-test-123"
    data = resp.json()
    assert data["request_id"] == "req-test-123"
    assert data["filename"] == "track.wav"
    assert data["predicted_label"] == "electronic"
    assert data["confidence"] == 0.82
    assert len(data["top_k"]) == 4
    assert len(data["active_labels"]) == 3
    assert data["score_mode"] == "sigmoid"
    assert data["model_version"] == "fake-distilhubert-v1"
    assert data["duration_sec"] == 2.5


def test_predict_happy_path_flac(client: TestClient) -> None:
    flac = make_audio_bytes(duration_sec=1.5, audio_format="FLAC")
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("sample.flac", flac, "audio/flac")},
    )
    assert resp.status_code == 200
    assert len(resp.json()["top_k"]) == 3


def test_predict_empty_file_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "EMPTY_FILE"


def test_predict_unsupported_extension_returns_415(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("photo.jpg", b"\xff\xd8\xff\xe0", "image/jpeg")},
    )
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "UNSUPPORTED_FORMAT"


def test_predict_unsupported_content_type_with_wav_ext_returns_415(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("spoof.wav", b"hello world", "text/plain")},
    )
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "UNSUPPORTED_FORMAT"


def test_predict_corrupt_wav_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("broken.wav", b"not real audio bytes", "audio/wav")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_AUDIO"


def test_predict_silent_audio_returns_400(client: TestClient) -> None:
    silent = make_audio_bytes(duration_sec=2.0, amplitude=0.0)
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("quiet.wav", silent, "audio/wav")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "AUDIO_TOO_QUIET"


def test_predict_too_long_audio_returns_422(client: TestClient) -> None:
    # test_settings has max_audio_seconds=10.0; 12s @ 8kHz fits under 1 MB upload cap
    long_wav = make_audio_bytes(duration_sec=12.0, sample_rate=8000)
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("long.wav", long_wav, "audio/wav")},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "AUDIO_TOO_LONG"


def test_predict_oversized_file_returns_413(client: TestClient) -> None:
    # test_settings has max_upload_mb=1
    oversized = b"0" * (1024 * 1024 + 100 * 1024)
    resp = client.post(
        "/api/v1/predict",
        files={"file": ("huge.wav", oversized, "audio/wav")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_predict_invalid_top_k_returns_422(client: TestClient) -> None:
    wav = make_audio_bytes(duration_sec=1.0)
    for bad_k in (0, 11):
        resp = client.post(
            f"/api/v1/predict?top_k={bad_k}",
            files={"file": ("clip.wav", wav, "audio/wav")},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_unhandled_exception_returns_500_without_traceback(test_settings: Settings) -> None:
    class _ExplodingClassifier(FakeAudioClassifier):
        def predict(self, features: np.ndarray, top_k: int = 3) -> PredictionOutput:
            raise RuntimeError("secret internal failure details")

    app = create_app(settings=test_settings, classifier=_ExplodingClassifier())
    with TestClient(app, raise_server_exceptions=False) as exploding_client:
        wav = make_audio_bytes(duration_sec=1.0)
        resp = exploding_client.post(
            "/api/v1/predict",
            files={"file": ("clip.wav", wav, "audio/wav")},
        )
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert "secret internal failure" not in body["error"]["message"]
    assert "Traceback" not in resp.text
