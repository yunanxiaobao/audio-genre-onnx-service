.PHONY: install install-export lint format typecheck test test-contract check serve export benchmark parity download-model docker-build docker-run

install:
	uv sync

install-export:
	uv sync --extra export

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src

test:
	uv run pytest --cov=audio_clf --cov-report=term-missing

test-contract:
	uv run pytest tests/integration/test_onnx_contract.py -v

check: lint typecheck test

serve:
	uv run uvicorn audio_clf.main:app --host 0.0.0.0 --port 8000

export:
	uv run --extra export python scripts/export_onnx.py --model-dir artifacts/pytorch_checkpoint --output-dir artifacts

benchmark:
	uv run --extra export python scripts/benchmark.py --model-dir artifacts/pytorch_checkpoint --artifacts-dir artifacts

parity:
	uv run --extra export python scripts/verify_e2e_parity.py --model-dir artifacts/pytorch_checkpoint --artifacts-dir artifacts --update-report docs/benchmarks.md

download-model:
	uv run python scripts/download_model.py

docker-build:
	docker build -t audio-clf:local .

docker-run:
	docker run --rm -p 8000:8000 -v "$$(pwd)/artifacts:/models:ro" -e AUDIO_CLF_MODEL_PATH=/models/model_int8.onnx -e AUDIO_CLF_LABELS_PATH=/models/labels.json audio-clf:local
