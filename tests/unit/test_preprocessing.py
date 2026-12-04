"""Unit tests for PyTorch-free audio decoding, resampling, windowing, and validation."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from audio_clf.core.exceptions import (
    AudioTooLongError,
    AudioTooQuietError,
    EmptyFileError,
    InvalidAudioError,
)
from audio_clf.core.preprocessing import (
    center_crop_or_pad,
    compute_rms_db,
    preprocess_audio_bytes,
    resample_waveform,
)
from tests.conftest import make_audio_bytes


def test_preprocess_mono_16k_wav_pads_to_window() -> None:
    wav = make_audio_bytes(duration_sec=2.0, sample_rate=16000, channels=1)
    result = preprocess_audio_bytes(wav, target_sr=16000, window_seconds=8.0)

    assert result.features.shape == (1, 16000 * 8)
    assert result.features.dtype == np.float32
    assert result.original_sample_rate == 16000
    assert result.duration_sec == pytest.approx(2.0, abs=0.01)
    assert result.rms_db > -40.0
    # Trailing zero-padding region must be all zeros
    assert np.all(result.features[0, 32000:] == 0.0)


def test_preprocess_stereo_44100_resamples_and_downmixes() -> None:
    wav = make_audio_bytes(duration_sec=3.0, sample_rate=44100, channels=2)
    result = preprocess_audio_bytes(wav, target_sr=16000, window_seconds=8.0)

    assert result.features.shape == (1, 16000 * 8)
    assert result.original_sample_rate == 44100
    assert result.duration_sec == pytest.approx(3.0, abs=0.01)
    assert np.max(np.abs(result.features)) > 0.1


def test_preprocess_longer_audio_center_crops() -> None:
    # 12s signal: first 2s and last 2s are silent; middle 8s has sine wave
    sr = 16000
    t_mid = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
    middle = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_mid)).astype(np.float32)
    full = np.concatenate(
        [np.zeros(sr * 2, dtype=np.float32), middle, np.zeros(sr * 2, dtype=np.float32)]
    )
    buf = io.BytesIO()
    sf.write(buf, full, sr, format="WAV", subtype="FLOAT")

    result = preprocess_audio_bytes(
        buf.getvalue(), target_sr=sr, window_seconds=8.0, max_audio_seconds=20.0
    )

    assert result.features.shape == (1, sr * 8)
    assert np.max(np.abs(result.features[0] - middle)) < 1e-6


@pytest.mark.parametrize("audio_format", ["FLAC", "OGG"])
def test_preprocess_supports_flac_and_ogg(audio_format: str) -> None:
    raw = make_audio_bytes(duration_sec=1.5, sample_rate=16000, audio_format=audio_format)
    result = preprocess_audio_bytes(raw, target_sr=16000, window_seconds=8.0)
    assert result.features.shape == (1, 16000 * 8)


def test_preprocess_empty_bytes_raises() -> None:
    with pytest.raises(EmptyFileError):
        preprocess_audio_bytes(b"")


def test_preprocess_corrupt_bytes_raises() -> None:
    with pytest.raises(InvalidAudioError):
        preprocess_audio_bytes(b"not a valid audio stream at all")


def test_preprocess_silent_audio_raises() -> None:
    silent = make_audio_bytes(duration_sec=2.0, amplitude=0.0)
    with pytest.raises(AudioTooQuietError):
        preprocess_audio_bytes(silent, min_rms_db=-40.0)


def test_preprocess_too_long_audio_raises() -> None:
    long_wav = make_audio_bytes(duration_sec=12.0, sample_rate=16000)
    with pytest.raises(AudioTooLongError):
        preprocess_audio_bytes(long_wav, max_audio_seconds=10.0)


def test_center_crop_or_pad_exact_length() -> None:
    arr = np.arange(10, dtype=np.float32)
    cropped = center_crop_or_pad(arr, target_len=4)
    assert np.array_equal(cropped, np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32))

    padded = center_crop_or_pad(arr[:3], target_len=5)
    assert np.array_equal(padded, np.array([0.0, 1.0, 2.0, 0.0, 0.0], dtype=np.float32))


def test_resample_same_rate_noop_and_rms_db() -> None:
    arr = np.ones(1600, dtype=np.float32)
    out = resample_waveform(arr, orig_sr=16000, target_sr=16000)
    assert np.array_equal(out, arr)
    assert compute_rms_db(arr) == pytest.approx(0.0, abs=1e-4)


def test_resample_matches_librosa_ceil_length_on_non_integer_ratio() -> None:
    # 661,794 samples @ 22,050 Hz -> ceil(661794 * 16000 / 22050) = 480,214 (librosa fix=True)
    arr = np.zeros(661794, dtype=np.float32)
    out = resample_waveform(arr, orig_sr=22050, target_sr=16000)
    assert out.shape == (480214,)
    assert out.dtype == np.float32
