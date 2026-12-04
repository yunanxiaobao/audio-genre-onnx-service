"""Unit tests for ONNX inference wrapper, score activation, and missing-artifact checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from audio_clf.core.exceptions import ModelNotReadyError
from audio_clf.core.inference import ONNXAudioClassifier, compute_scores


def test_compute_scores_sigmoid_numerically_stable() -> None:
    logits = np.array([-1000.0, 0.0, 1000.0], dtype=np.float32)
    probs = compute_scores(logits, "sigmoid")
    assert np.all(np.isfinite(probs))
    assert probs[0] == pytest.approx(0.0, abs=1e-9)
    assert probs[1] == pytest.approx(0.5, abs=1e-9)
    assert probs[2] == pytest.approx(1.0, abs=1e-9)


def test_compute_scores_softmax_sums_to_one() -> None:
    logits = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
    probs = compute_scores(logits, "softmax")
    assert np.all(np.isfinite(probs))
    assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-6)
    assert probs[2] > probs[1] > probs[0]


def test_onnx_classifier_raises_when_model_missing(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"0": "rock"}), encoding="utf-8")

    with pytest.raises(ModelNotReadyError, match="ONNX model file not found"):
        ONNXAudioClassifier(tmp_path / "nonexistent.onnx", labels_path)


def test_onnx_classifier_raises_when_labels_missing_or_empty(tmp_path: Path) -> None:
    fake_model = tmp_path / "model.onnx"
    fake_model.write_bytes(b"placeholder")

    with pytest.raises(ModelNotReadyError, match="Labels mapping file not found"):
        ONNXAudioClassifier(fake_model, tmp_path / "missing.json")

    empty_labels = tmp_path / "empty.json"
    empty_labels.write_text("{}", encoding="utf-8")
    with pytest.raises(ModelNotReadyError, match="Labels mapping is empty"):
        ONNXAudioClassifier(fake_model, empty_labels)


def test_onnx_classifier_predict_with_mocked_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model = tmp_path / "model.onnx"
    fake_model.write_bytes(b"placeholder")
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({"0": "ambient", "1": "rock", "2": "jazz"}), encoding="utf-8")

    class _MockSession:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input_values")]

        def run(self, output_names: object, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert "input_values" in input_feed
            # Logits favoring jazz (2) > ambient (0) > rock (1)
            return [np.array([[0.5, -2.0, 2.0]], dtype=np.float32)]

    monkeypatch.setattr("audio_clf.core.inference.ort.InferenceSession", _MockSession)

    clf = ONNXAudioClassifier(
        fake_model,
        labels_path,
        model_version="test-v1",
        score_mode="sigmoid",
        active_threshold=0.5,
    )
    assert clf.is_ready is True
    assert clf.num_labels == 3
    assert clf.model_version == "test-v1"

    out = clf.predict(np.zeros((1, 16000), dtype=np.float32), top_k=10)
    assert out.predicted_label == "jazz"
    assert len(out.top_k) == 3  # clamped to num_labels
    assert [p.label for p in out.top_k] == ["jazz", "ambient", "rock"]
    assert [p.label for p in out.active_labels] == ["jazz", "ambient"]
    assert out.inference_time_ms >= 0.0
