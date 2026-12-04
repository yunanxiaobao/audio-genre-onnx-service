"""Domain exceptions for audio preprocessing and model inference."""

from __future__ import annotations


class AudioClfError(Exception):
    """Base domain error with a stable machine-readable error code."""

    code: str = "AUDIO_CLF_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class EmptyFileError(AudioClfError):
    code = "EMPTY_FILE"


class UnsupportedFormatError(AudioClfError):
    code = "UNSUPPORTED_FORMAT"


class FileTooLargeError(AudioClfError):
    code = "FILE_TOO_LARGE"


class InvalidAudioError(AudioClfError):
    code = "INVALID_AUDIO"


class AudioTooLongError(AudioClfError):
    code = "AUDIO_TOO_LONG"


class AudioTooQuietError(AudioClfError):
    code = "AUDIO_TOO_QUIET"


class ModelNotReadyError(AudioClfError):
    code = "MODEL_NOT_READY"
