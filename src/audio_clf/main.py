"""FastAPI application entrypoint, lifespan management, middleware, and error handlers."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from audio_clf import __version__
from audio_clf.api.routes import router
from audio_clf.api.schemas import ErrorDetail, ErrorResponse
from audio_clf.config import Settings, get_settings
from audio_clf.core.exceptions import (
    AudioClfError,
    AudioTooLongError,
    AudioTooQuietError,
    EmptyFileError,
    FileTooLargeError,
    InvalidAudioError,
    ModelNotReadyError,
    UnsupportedFormatError,
)
from audio_clf.core.inference import AudioClassifier, ONNXAudioClassifier
from audio_clf.monitoring.logging import setup_logging

logger = logging.getLogger(__name__)

_ERROR_STATUS_MAP: dict[type[AudioClfError], int] = {
    EmptyFileError: 400,
    InvalidAudioError: 400,
    AudioTooQuietError: 400,
    FileTooLargeError: 413,
    UnsupportedFormatError: 415,
    AudioTooLongError: 422,
    ModelNotReadyError: 503,
}


def _error_response(status_code: int, code: str, message: str, request: Request) -> JSONResponse:
    request_id: str | None = getattr(request.state, "request_id", None)
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id))
    return JSONResponse(status_code=status_code, content=body.model_dump())


def create_app(
    settings: Settings | None = None,
    classifier: AudioClassifier | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings if settings is not None else get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        setup_logging(resolved_settings.log_level)
        application.state.settings = resolved_settings

        if classifier is not None:
            application.state.classifier = classifier
        else:
            try:
                application.state.classifier = ONNXAudioClassifier(
                    model_path=resolved_settings.model_path,
                    labels_path=resolved_settings.labels_path,
                    model_version=resolved_settings.model_version,
                    num_threads=resolved_settings.onnx_threads,
                    score_mode=resolved_settings.score_mode,
                    active_threshold=resolved_settings.active_threshold,
                )
                logger.info(
                    "ONNX classifier loaded",
                    extra={
                        "model_path": str(resolved_settings.model_path),
                        "model_version": resolved_settings.model_version,
                        "onnx_threads": resolved_settings.onnx_threads,
                    },
                )
            except ModelNotReadyError as exc:
                application.state.classifier = None
                logger.error(
                    "Model failed to load during startup; service running in degraded mode",
                    extra={"reason": exc.message},
                )
        yield

    application = FastAPI(
        title="Music Genre Classification Service (DistilHuBERT ONNX)",
        version=__version__,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.classifier = classifier
    application.include_router(router)

    @application.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    @application.exception_handler(AudioClfError)
    async def audio_clf_error_handler(request: Request, exc: AudioClfError) -> JSONResponse:
        status_code = _ERROR_STATUS_MAP.get(type(exc), 400)
        return _error_response(status_code, exc.code, exc.message, request)

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", []))
        msg = first_err.get("msg", "Invalid request parameters.")
        detail = f"{loc}: {msg}" if loc else str(msg)
        return _error_response(422, "VALIDATION_ERROR", detail, request)

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(exc.status_code, f"HTTP_{exc.status_code}", str(exc.detail), request)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server error",
            extra={"request_id": getattr(request.state, "request_id", None)},
        )
        return _error_response(500, "INTERNAL_SERVER_ERROR", "Internal server error.", request)

    return application


app = create_app()
