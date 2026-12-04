"""FastAPI dependency providers for settings and the loaded classifier."""

from __future__ import annotations

from fastapi import Request

from audio_clf.config import Settings, get_settings
from audio_clf.core.exceptions import ModelNotReadyError
from audio_clf.core.inference import AudioClassifier


def get_app_settings(request: Request) -> Settings:
    """Return app-scoped settings instance."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings if settings is not None else get_settings()


def get_classifier(request: Request) -> AudioClassifier:
    """Return initialized inference engine or raise ModelNotReadyError (503)."""
    classifier: AudioClassifier | None = getattr(request.app.state, "classifier", None)
    if classifier is None or not classifier.is_ready:
        raise ModelNotReadyError(
            "Model is not loaded. Verify AUDIO_CLF_MODEL_PATH and AUDIO_CLF_LABELS_PATH."
        )
    return classifier
