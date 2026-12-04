"""PyTorch-free audio decoding, validation, resampling, and windowing for DistilHuBERT."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import soxr

from audio_clf.core.exceptions import (
    AudioTooLongError,
    AudioTooQuietError,
    EmptyFileError,
    InvalidAudioError,
)


@dataclass(frozen=True)
class ProcessedAudio:
    """Validated, resampled, and windowed audio ready for ONNX inference."""

    features: np.ndarray
    duration_sec: float
    original_sample_rate: int
    rms_db: float


def compute_rms_db(waveform: np.ndarray) -> float:
    """Compute root-mean-square loudness in decibels (dBFS)."""
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    return float(20.0 * np.log10(rms + 1e-9))


def resample_waveform(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio using libsoxr with librosa-compatible output length."""
    if orig_sr == target_sr:
        return waveform.astype(np.float32, copy=False)
    resampled = np.asarray(
        soxr.resample(waveform, orig_sr, target_sr, quality="HQ"),
        dtype=np.float32,
    )
    # Match librosa.resample(fix=True): ceil(len * target_sr / orig_sr) prevents a 1-sample
    # center-crop offset on non-integer-ratio durations (e.g. 22.05 kHz -> 16 kHz).
    expected_len = math.ceil(waveform.shape[0] * target_sr / orig_sr)
    if resampled.shape[0] < expected_len:
        padded = np.zeros(expected_len, dtype=np.float32)
        padded[: resampled.shape[0]] = resampled
        return padded
    return resampled[:expected_len]


def center_crop_or_pad(waveform: np.ndarray, target_len: int) -> np.ndarray:
    """Center-crop longer waveforms or right-zero-pad shorter ones to a fixed length."""
    n = waveform.shape[0]
    if n >= target_len:
        start = (n - target_len) // 2
        return waveform[start : start + target_len].astype(np.float32, copy=False)
    padded = np.zeros(target_len, dtype=np.float32)
    padded[:n] = waveform
    return padded


def preprocess_audio_bytes(
    data: bytes,
    *,
    target_sr: int = 16000,
    window_seconds: float = 8.0,
    max_audio_seconds: float = 60.0,
    min_rms_db: float = -40.0,
) -> ProcessedAudio:
    """Decode audio bytes and produce (1, target_sr * window_seconds) float32 tensor.

    DistilHuBERT's preprocessor_config specifies ``do_normalize: false``, so the model
    expects raw 16 kHz mono float32 waveforms without zero-mean/unit-variance scaling.
    """
    if not data:
        raise EmptyFileError("Uploaded audio file is empty.")

    try:
        waveform, orig_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception as exc:
        raise InvalidAudioError(
            "Unable to decode audio file. Supported formats: WAV, FLAC, OGG."
        ) from exc

    waveform_arr = np.asarray(waveform, dtype=np.float32)
    if orig_sr <= 0 or waveform_arr.size == 0:
        raise InvalidAudioError("Decoded audio contains no samples.")

    if waveform_arr.ndim == 2:
        waveform_arr = waveform_arr.mean(axis=1, dtype=np.float32)
    elif waveform_arr.ndim != 1:
        raise InvalidAudioError(f"Unsupported audio array shape: {waveform_arr.shape}.")

    if not np.all(np.isfinite(waveform_arr)):
        raise InvalidAudioError("Decoded audio contains NaN or infinite values.")

    duration_sec = float(waveform_arr.shape[0] / orig_sr)
    if duration_sec > max_audio_seconds:
        raise AudioTooLongError(
            f"Audio duration ({duration_sec:.2f}s) exceeds maximum allowed "
            f"({max_audio_seconds:.1f}s)."
        )

    mono_target = resample_waveform(waveform_arr, orig_sr=int(orig_sr), target_sr=target_sr)

    rms_db = compute_rms_db(mono_target)
    if rms_db < min_rms_db:
        raise AudioTooQuietError(
            f"Audio signal is too quiet ({rms_db:.1f} dB < {min_rms_db:.1f} dB threshold)."
        )

    target_len = int(round(target_sr * window_seconds))
    windowed = center_crop_or_pad(mono_target, target_len=target_len)
    features = np.ascontiguousarray(windowed[None, :], dtype=np.float32)

    return ProcessedAudio(
        features=features,
        duration_sec=round(duration_sec, 4),
        original_sample_rate=int(orig_sr),
        rms_db=round(rms_db, 2),
    )
