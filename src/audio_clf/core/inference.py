"""ONNX Runtime CPU inference engine decoupled behind a minimal classifier protocol."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import onnxruntime as ort

from audio_clf.core.exceptions import ModelNotReadyError

ScoreMode = Literal["sigmoid", "softmax"]


@dataclass(frozen=True)
class GenrePrediction:
    label: str
    score: float


@dataclass(frozen=True)
class PredictionOutput:
    predicted_label: str
    confidence: float
    top_k: list[GenrePrediction]
    active_labels: list[GenrePrediction]
    score_mode: ScoreMode
    inference_time_ms: float
    model_version: str


class AudioClassifier(Protocol):
    """Minimal inference interface so API routes can be tested with fake engines."""

    @property
    def model_version(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...

    def predict(self, features: np.ndarray, top_k: int = 3) -> PredictionOutput: ...


def compute_scores(logits: np.ndarray, mode: ScoreMode) -> np.ndarray:
    """Convert raw model logits into probabilities via sigmoid (multi-label) or softmax."""
    x = np.asarray(logits, dtype=np.float64)
    if mode == "sigmoid":
        # Numerically stable sigmoid
        pos = np.where(x >= 0, x, 0.0)
        neg = np.where(x < 0, x, 0.0)
        exp_neg = np.exp(-pos)
        exp_pos = np.exp(neg)
        return np.where(x >= 0, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos))
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


class ONNXAudioClassifier:
    """Thread-bounded CPU ONNX Runtime classifier for fine-tuned DistilHuBERT."""

    def __init__(
        self,
        model_path: Path,
        labels_path: Path,
        *,
        model_version: str = "distilhubert-jamendo-29genre-int8-v1",
        num_threads: int = 2,
        score_mode: ScoreMode = "sigmoid",
        active_threshold: float = 0.20,
    ) -> None:
        if not model_path.exists():
            raise ModelNotReadyError(f"ONNX model file not found: {model_path}")
        if not labels_path.exists():
            raise ModelNotReadyError(f"Labels mapping file not found: {labels_path}")

        raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        self._labels: dict[int, str] = {int(k): str(v) for k, v in raw_labels.items()}
        if not self._labels:
            raise ModelNotReadyError(f"Labels mapping is empty: {labels_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._model_version = model_version
        self._score_mode: ScoreMode = score_mode
        self._active_threshold = active_threshold

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def num_labels(self) -> int:
        return len(self._labels)

    def predict(self, features: np.ndarray, top_k: int = 3) -> PredictionOutput:
        """Run CPU inference on preprocessed (1, T) float32 waveform tensor."""
        inp = np.ascontiguousarray(features, dtype=np.float32)
        t0 = time.perf_counter()
        raw_outputs = self._session.run(None, {self._input_name: inp})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        logits = np.asarray(raw_outputs[0][0], dtype=np.float32)
        probs = compute_scores(logits, self._score_mode)

        clamped_k = max(1, min(top_k, len(self._labels)))
        sorted_indices = np.argsort(probs)[::-1]

        top_predictions = [
            GenrePrediction(label=self._labels[int(idx)], score=round(float(probs[idx]), 6))
            for idx in sorted_indices[:clamped_k]
        ]
        active = [
            GenrePrediction(label=self._labels[int(idx)], score=round(float(probs[idx]), 6))
            for idx in sorted_indices
            if float(probs[idx]) >= self._active_threshold
        ]

        return PredictionOutput(
            predicted_label=top_predictions[0].label,
            confidence=top_predictions[0].score,
            top_k=top_predictions,
            active_labels=active,
            score_mode=self._score_mode,
            inference_time_ms=round(elapsed_ms, 2),
            model_version=self._model_version,
        )
