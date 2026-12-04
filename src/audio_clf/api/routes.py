"""HTTP routes for health checks and audio genre prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from audio_clf.api.dependencies import get_app_settings, get_classifier
from audio_clf.api.schemas import ErrorResponse, GenreScore, HealthResponse, PredictionResponse
from audio_clf.config import Settings
from audio_clf.core.exceptions import FileTooLargeError, UnsupportedFormatError
from audio_clf.core.inference import AudioClassifier
from audio_clf.core.preprocessing import preprocess_audio_bytes

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg"})
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "",
        "application/octet-stream",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/vnd.wave",
        "audio/flac",
        "audio/x-flac",
        "audio/ogg",
        "application/ogg",
    }
)
_READ_CHUNK_BYTES = 64 * 1024
_MULTIPART_OVERHEAD_BYTES = 64 * 1024


def _validate_file_metadata(upload: UploadFile) -> str:
    filename = (upload.filename or "").strip()
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported file extension '{suffix or '<none>'}'. Allowed: {allowed_str}."
        )

    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedFormatError(
            f"Unsupported Content-Type '{content_type}'. Allowed audio formats: WAV, FLAC, OGG."
        )
    return filename


def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    tags=["health"],
)
def health(request: Request) -> JSONResponse:
    """Liveness/readiness probe verifying that the ONNX session is loaded."""
    classifier: AudioClassifier | None = getattr(request.app.state, "classifier", None)
    ready = classifier is not None and classifier.is_ready
    payload = HealthResponse(
        status="ok" if ready else "degraded",
        model_loaded=ready,
        model_version=classifier.model_version if ready and classifier is not None else None,
    )
    return JSONResponse(status_code=200 if ready else 503, content=payload.model_dump())


@router.post(
    "/api/v1/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["inference"],
)
def predict(
    request: Request,
    file: Annotated[UploadFile, File(description="Audio file (WAV, FLAC, or OGG)")],
    top_k: Annotated[int, Query(ge=1, le=10, description="Number of top genres to return")] = 3,
    settings: Annotated[Settings, Depends(get_app_settings)] = ...,  # type: ignore[assignment]
    classifier: Annotated[AudioClassifier, Depends(get_classifier)] = ...,  # type: ignore[assignment]
) -> PredictionResponse:
    """Run CPU ONNX music genre classification on an uploaded audio file.

    Defined as a synchronous ``def`` route so FastAPI executes CPU-bound audio decoding
    and ONNX Runtime inference in its threadpool without blocking the ASGI event loop.
    """
    filename = _validate_file_metadata(file)

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None and content_length_hdr.isdigit():
        if int(content_length_hdr) > settings.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES:
            raise FileTooLargeError(
                f"Request payload exceeds maximum allowed size of {settings.max_upload_mb} MB."
            )

    raw_bytes = _read_upload_bounded(file, max_bytes=settings.max_upload_bytes)

    processed = preprocess_audio_bytes(
        raw_bytes,
        target_sr=settings.sample_rate,
        window_seconds=settings.window_seconds,
        max_audio_seconds=settings.max_audio_seconds,
        min_rms_db=settings.min_rms_db,
    )

    result = classifier.predict(processed.features, top_k=top_k)
    request_id = str(getattr(request.state, "request_id", ""))

    logger.info(
        "Inference completed",
        extra={
            "request_id": request_id,
            "audio_filename": filename,
            "duration_sec": processed.duration_sec,
            "rms_db": processed.rms_db,
            "predicted_label": result.predicted_label,
            "confidence": result.confidence,
            "inference_time_ms": result.inference_time_ms,
            "model_version": result.model_version,
        },
    )

    return PredictionResponse(
        request_id=request_id,
        filename=filename,
        duration_sec=processed.duration_sec,
        rms_db=processed.rms_db,
        predicted_label=result.predicted_label,
        confidence=result.confidence,
        top_k=[GenreScore(label=p.label, score=p.score) for p in result.top_k],
        active_labels=[GenreScore(label=p.label, score=p.score) for p in result.active_labels],
        score_mode=result.score_mode,
        inference_time_ms=result.inference_time_ms,
        model_version=result.model_version,
    )
