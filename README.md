# Audio Genre Classification Microservice (DistilHuBERT ONNX)

[![CI](https://github.com/yunanxiaobao/audio-genre-onnx-service/actions/workflows/ci.yml/badge.svg)](https://github.com/yunanxiaobao/audio-genre-onnx-service/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-485%20MB-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A CPU-first inference microservice refactored from an undergraduate thesis ([MCS18](https://github.com/yunanxiaobao/MCS18)): fine-tuned **DistilHuBERT** classifying **29 music genres** (MTG-Jamendo), decoupled from PyTorch via **ONNX Runtime + selective INT8 dynamic quantization**, with zero-drift `soxr` audio preprocessing, defensive input validation, structured JSON logging, automated tests, and a 485 MB non-root Docker image.

[Benchmarks & Parity Report](docs/benchmarks.md) · [Original Thesis Repo (MCS18)](https://github.com/yunanxiaobao/MCS18/tree/main/src/services/ml-inference)

---

## Architecture

```mermaid
flowchart LR
    Client["Client (curl / Web App)"] -->|"multipart/form-data (WAV / FLAC / OGG)"| MW["FastAPI Middleware<br/>X-Request-ID & JSON Access Log"]
    MW --> Health["GET /health<br/>200 OK / 503 Degraded"]
    MW --> Predict["POST /api/v1/predict<br/>Sync def (Threadpool)"]
    Predict --> Val["Defensive Validation<br/>Ext & MIME · 10 MB Bounded Read"]
    Val --> Prep["Audio Preprocessing (No PyTorch)<br/>soundfile → Mono → soxr 16 kHz<br/>Max 60s · RMS ≥ -40 dB · 8s Center Crop"]
    Prep --> ORT["ONNXAudioClassifier (CPU)<br/>DistilHuBERT INT8 · intra_op_threads=2<br/>Sigmoid Multi-Label / Softmax"]
    ORT --> Resp["Typed JSON Response<br/>top_k · active_labels · inference_time_ms"]

    subgraph Offline["Offline Export Pipeline (--extra export)"]
        PT["Fine-tuned PyTorch Checkpoint<br/>(90.40 MiB safetensors)"] --> Export["scripts/export_onnx.py<br/>ONNX FP32 → Dynamic INT8"]
        Export --> Artifacts["artifacts/ (gitignored)<br/>model_int8.onnx · labels.json"]
    end
    Artifacts -.->|"Mounted read-only (/models)"| ORT
```

---

## Key Engineering Highlights

- **Zero PyTorch / Librosa / SciPy at Runtime**: Replaced the original PyTorch + `librosa` stack with `onnxruntime` + `soundfile` + `soxr` + `numpy`, isolating export/benchmark tools under `[project.optional-dependencies.export]`. Calling `soxr.resample(..., quality="HQ")` with `librosa`-compatible ceiling length alignment matches `librosa.load` with **`0.00e+00` waveform MAE** across 20 real 22.05 kHz multi-genre tracks.
- **Selective INT8 Dynamic Quantization (Measured on Real Music)**: Quantizing only `MatMul`/`Gemm` (preserving the 7-layer 1D Conv feature extractor in FP32) reduced model size by **46.6%** (`90.46 → 48.28 MiB`) and CPU P95 latency by **14.2%** (`312.27 → 267.83 ms` vs. PyTorch FP32) with **`0.99994`** cosine similarity and **`100.0%` Top-1 agreement** across 20 real songs.
- **Training–Serving Skew Remediation**: Unified serving inference on **8-second center cropping + `sigmoid`** to match the `multi_label_classification` checkpoint config and offline thesis script (fixing the original web API's drift to full-length `softmax`), while keeping `AUDIO_CLF_SCORE_MODE=softmax` configurable and preserving the `-40 dB` RMS silence guard.
- **Slim, Non-Root Container (485 MB)**: Two-stage `python:3.11-slim` + `uv` build running as non-root `appuser` with stdlib Python `HEALTHCHECK` (no `curl`, no `torch`). Profiling image layers with `docker history` identified 143 MB `scipy` used solely for resampling; switching to 1.2 MB `soxr` cut the runtime image from **696 MB → 485 MB (-30.3%)**.
- **Production Reliability & Automated Quality Gates**: Synchronous `def` inference route offloaded to FastAPI's threadpool (preventing ASGI event-loop starvation), bounded streaming uploads (`413`), graceful startup degradation (`503`), uniform error JSON envelopes with `X-Request-ID`, `ruff` + strict `mypy`, unit/integration tests + optional real-ONNX contract tests, and GitHub Actions CI.

---

## Benchmarks & End-to-End Numerical Parity (CPU, Measured)

Environment: WSL2 Linux x86_64, Python `3.11.18`, PyTorch `2.15.0+cpu`, ONNX Runtime `1.32.0` (`CPUExecutionProvider`), pinned to `2` intra-op threads, input `(1, 128000)` = 8s @ 16 kHz mono float32. Full details and reproduction commands in [docs/benchmarks.md](docs/benchmarks.md).

### 1. Pure Quantization & Latency (20 Real GTZAN Tracks, Identical Waveform Input)

Evaluated on 20 real 30-second music clips from GTZAN (`10 genres × 2 tracks`, 22.05 kHz WAV), center-cropped to 8s @ 16 kHz, 20 timed runs after 5 warmups:

| Runtime | Model Size (MiB) | Avg Latency (ms) | P50 (ms) | P95 (ms) | Max Logit Diff | Sigmoid Prob MAE | Cosine Sim | Top-1 Match | Top-5 Overlap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (CPU) | 90.40 | 298.08 | 296.42 | 312.27 | 0.000000 | 0.000000 | 1.000000 | 100.0% | 100.0% |
| ONNX FP32 (CPU) | 90.46 | 275.51 | 269.87 | 295.33 | 0.000021 | 0.000000 | 1.000000 | 100.0% | 100.0% |
| ONNX INT8 Dynamic (CPU) | **48.28 (-46.6%)** | **255.58 (-14.3%)** | **253.91** | **267.83 (-14.2%)** | 0.301520 | 0.001724 | **0.999942** | **100.0%** | **96.0%** |

### 2. End-to-End Parity (Preprocessing Swap + Quantization vs. Legacy `librosa` + PyTorch FP32)

Evaluated end-to-end from raw encoded WAV bytes across the same 20 real GTZAN tracks (`22.05 kHz -> 16 kHz` resampling + 8s center crop):

| Pipeline vs. Legacy Baseline | Waveform MAE | Max Logit Diff | Sigmoid Prob MAE | Cosine Sim | Top-1 Match | Top-3 Overlap | Top-5 Overlap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `soundfile + soxr + ONNX FP32` (preprocessing swap only) | **`0.00e+00`** | 0.000021 | 0.000000 | 1.000000 | 100.0% | 100.0% | 100.0% |
| `soundfile + soxr + ONNX INT8` (full production E2E) | **`0.00e+00`** | 0.301520 | 0.001724 | **0.999942** | **100.0%** | **95.0%** | **96.0%** |

> **Scope note**: Due to the size and licensing of the full MTG-Jamendo dataset, this repository reports reproducible CPU latency and end-to-end numerical parity rather than full-dataset Macro-F1.

---

## Quick Start

### Prerequisites
- **Local run**: Linux / WSL2 / macOS, Python **3.11** (managed via [`uv`](https://docs.astral.sh/uv/)), `libsndfile1` (`sudo apt-get install -y libsndfile1` on Debian/Ubuntu)
- **Container run**: Docker

### 1. Obtain the ONNX Model Artifacts

Large binary weights (`*.onnx`, `*.safetensors`) are excluded from Git and distributed via **GitHub Releases** (verified against [config/model_manifest.json](config/model_manifest.json)):

**Option A — Download from GitHub Release (`v1.0.0`) with SHA-256 verification (Recommended)**:
```bash
uv run python scripts/download_model.py
# Equivalent explicit URL:
# uv run python scripts/download_model.py \
#   --base-url https://github.com/yunanxiaobao/audio-genre-onnx-service/releases/download/v1.0.0
```

**Option B — Export locally from the thesis PyTorch checkpoint**:
```bash
# Place model.safetensors, config.json, id2label.json, preprocessor_config.json
# in artifacts/pytorch_checkpoint/ (from https://github.com/yunanxiaobao/MCS18)
uv sync --extra export
uv run python scripts/export_onnx.py \
  --model-dir artifacts/pytorch_checkpoint \
  --output-dir artifacts
# Optional: re-run CPU benchmark & E2E parity check
make benchmark
make parity
# Strip PyTorch/export dependencies back to pure CPU runtime
uv sync
```

### 2. Run Locally (One Command, Pure CPU)

```bash
uv sync
uv run uvicorn audio_clf.main:app --host 0.0.0.0 --port 8000
```

### 3. Run with Docker

```bash
docker build -t audio-clf:local .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/artifacts:/models:ro" \
  -e AUDIO_CLF_MODEL_PATH=/models/model_int8.onnx \
  -e AUDIO_CLF_LABELS_PATH=/models/labels.json \
  audio-clf:local
```

### 4. Call the API

```bash
# Health check
curl -s http://localhost:8000/health

# Predict music genres (WAV, FLAC, or OGG)
curl -s -X POST "http://localhost:8000/api/v1/predict?top_k=5" \
  -F "file=@sample.wav"
```

Example `200 OK` response (actual output from local INT8 container):
```json
{
  "request_id": "2d4acdfa-38bf-4fde-91fb-abb4c25cea32",
  "filename": "stereo44k.wav",
  "duration_sec": 3.0,
  "rms_db": -15.05,
  "predicted_label": "ambient",
  "confidence": 0.632825,
  "top_k": [
    {"label": "ambient", "score": 0.632825},
    {"label": "electronic", "score": 0.15698},
    {"label": "downtempo_chillout", "score": 0.14045}
  ],
  "active_labels": [
    {"label": "ambient", "score": 0.632825}
  ],
  "score_mode": "sigmoid",
  "inference_time_ms": 331.31,
  "model_version": "distilhubert-jamendo-29genre-int8-v1"
}
```

Example `400 Bad Request` error response (uniform envelope, never exposes tracebacks):
```json
{
  "error": {
    "code": "INVALID_AUDIO",
    "message": "Unable to decode audio file. Supported formats: WAV, FLAC, OGG.",
    "request_id": "0d25b021-e60e-46f1-829a-7eb805dd0c01"
  }
}
```

---

## API Reference

| Endpoint | Method | Description | Status Codes |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | Readiness/liveness probe verifying ONNX session state | `200 OK`, `503 Service Unavailable` |
| `/api/v1/predict` | `POST` | Multipart upload (`file`) + optional query `top_k` (`1..10`, default `3`) | `200`, `400`, `413`, `415`, `422`, `503` |
| `/docs` | `GET` | Interactive OpenAPI / Swagger UI | `200 OK` |

Configuration is loaded via `pydantic-settings` with the `AUDIO_CLF_` prefix. See [.env.example](.env.example) for all environment variables.

---

## Development & Testing

Unit and integration tests run without downloading `.onnx` weights (CI enforces lint, strict `mypy`, coverage `>= 80%`, and non-root Docker build). When local weights exist in `artifacts/`, an additional real-ONNX contract test (`tests/integration/test_onnx_contract.py`) automatically verifies real audio decoding, `soxr` resampling, and 29-class ONNX inference end-to-end.

```bash
# Install runtime + dev dependencies (Python 3.11, no PyTorch)
uv sync

# Lint, format, static types, and tests
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=audio_clf --cov-report=term-missing --cov-fail-under=80

# Run only the real-ONNX contract test (requires artifacts/model_int8.onnx)
make test-contract

# Or run all checks together
make check
```

---

## Design Decisions & Trade-offs

1. **Why Selective Dynamic INT8 (`MatMul`/`Gemm` Only) Gave -46.6% Size and -14.2% P95**:
   Unlike a 12-layer AST or Wav2Vec2-Base dominated by linear projections, DistilHuBERT consists of **7 1D Conv layers** followed by only **2 Transformer layers**. Leaving 1D Conv layers in FP32 avoids `ConvInteger` overhead and precision degradation while nearly halving weight size, achieving `100.0%` Top-1 parity on 20 real tracks, and removing PyTorch from the runtime container.
2. **Why `soundfile` + `soxr` Replaced `librosa` and `scipy` (and the 1-Sample Parity Bug Catch)**:
   DistilHuBERT's `preprocessor_config.json` sets `do_normalize: false` and takes raw 16 kHz waveforms (no spectrogram). Resampling was the sole runtime reason for `librosa` (`numba`/`llvmlite`/`scikit-learn`) or `scipy` (143 MB). Switching to `soxr` (~1.2 MB) cut 211 MB off the Docker image (`696 → 485 MB`). During end-to-end validation on 20 real 22.05 kHz GTZAN tracks, we caught a 1-sample output-length discrepancy (`soxr`: 480,213 vs. `librosa.resample(fix=True)`: 480,214 = `ceil(N * 16000 / 22050)`) that shifted the center-crop index by 1 sample and lowered Top-1 agreement to 90%. Aligning output length to `ceil(...)` restored **`0.00e+00` waveform MAE** and **`100.0%` Top-1 parity**.
3. **Why `def predict` Instead of `async def` + Thread Cap**:
   CPU ONNX inference is CPU-bound. Declaring `def predict` offloads work to FastAPI/AnyIO's worker threadpool so `/health` probes stay responsive under load, while `intra_op_num_threads=2` limits thread contention across concurrent requests.
4. **Why Degraded Startup (`503`) Over Crash-Looping**:
   If model artifacts are absent at startup, the service logs a structured `ERROR` and exposes `503` on `/health` and `/api/v1/predict`, giving container orchestrators an explicit readiness signal.
5. **Intentional Scope Restraint & Evolution Path**:
   Database audit logging, Prometheus/Grafana dashboards, and Kubernetes manifests are deliberately omitted for a single-node showcase to avoid unverified infrastructure bloat. For higher throughput (e.g., 100+ QPS), the natural evolution is horizontal scaling behind a load balancer, dynamic batching / Triton Inference Server, asynchronous PostgreSQL prediction logging, and Prometheus/Grafana latency & confidence-drift monitoring.

### Known Limitations
- **Audio format coverage**: Without `ffmpeg` in the slim image, only `WAV`, `FLAC`, and `OGG` (supported natively by `libsndfile1`) are accepted. Supporting `MP3`/`WebM` requires adding `ffmpeg` at the cost of a larger image and attack surface.
- **Full-dataset accuracy**: Re-evaluating Macro-F1 / ROC-AUC on the full MTG-Jamendo test split requires downloading the external dataset separately.

---

## Project Structure

```text
.
├── .github/workflows/ci.yml              # Lint, mypy, pytest (>=80% cov), Docker build & non-root check
├── .gitattributes                        # Marks docs/ as linguist-documentation
├── config/
│   ├── labels.json                       # 29 Jamendo music genre labels
│   └── model_manifest.json               # SHA-256 checksums for ONNX release artifacts
├── docs/
│   └── benchmarks.md                     # Measured CPU latency & 20-track real E2E parity report
├── scripts/
│   ├── export_onnx.py                    # PyTorch -> ONNX FP32 -> Dynamic INT8 quantization
│   ├── benchmark.py                      # Reproducible CPU latency & quantization benchmark
│   ├── verify_e2e_parity.py              # Legacy PyTorch+librosa vs new soxr+ONNX E2E parity check
│   └── download_model.py                 # GitHub Release artifact downloader with SHA-256 verification
├── src/audio_clf/
│   ├── main.py                           # App factory, lifespan model loading, middleware & error handlers
│   ├── config.py                         # Typed pydantic-settings configuration
│   ├── api/                              # routes.py, schemas.py, dependencies.py
│   ├── core/                             # preprocessing.py, inference.py, exceptions.py
│   └── monitoring/                       # logging.py (structured JSON logs)
├── tests/
│   ├── conftest.py                       # Synthetic audio helpers & FakeAudioClassifier
│   ├── unit/                             # test_preprocessing.py, test_inference.py
│   └── integration/                      # test_api.py, test_onnx_contract.py (optional real-model check)
├── Dockerfile                            # Multi-stage python:3.11-slim + uv, non-root appuser (485 MB)
├── Makefile                              # Developer, benchmark & Docker command shortcuts
├── pyproject.toml                        # Split runtime / export / dev dependencies + ruff/mypy config
└── uv.lock                               # Exact reproducible lockfile
```

---

## Upstream Licenses & Attribution

- **Code in this repository**: Licensed under the [MIT License](LICENSE).
- **Pretrained Backbone**: [DistilHuBERT](https://huggingface.co/ntu-spml/distilhubert) (`ntu-spml/distilhubert`), released under the **Apache-2.0 License**.
- **Fine-tuning Dataset**: [MTG-Jamendo Dataset](https://mtg.github.io/mtg-jamendo-dataset/), distributed under **Creative Commons (CC BY-NC-SA)** licenses for **non-commercial research and educational demonstration** only. Model weights fine-tuned on MTG-Jamendo are intended strictly for non-commercial academic/portfolio demonstration.
