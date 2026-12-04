"""Export fine-tuned DistilHuBERT checkpoint to ONNX FP32 and INT8 dynamically quantized models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForAudioClassification

SAMPLE_RATE = 16000
DEFAULT_WINDOW_SECONDS = 8


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LogitsWrapper(torch.nn.Module):
    """Wrap Hugging Face audio classification model to return raw logits tensor."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values).logits


def export_and_quantize(
    model_dir: Path,
    output_dir: Path,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    opset: int = 17,
    quantize_ops: list[str] | None = None,
) -> dict[str, object]:
    """Export PyTorch checkpoint to ONNX FP32 and INT8, plus labels.json and manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = output_dir / "model_fp32.onnx"
    prep_path = output_dir / "model_fp32_prep.onnx"
    int8_path = output_dir / "model_int8.onnx"
    labels_path = output_dir / "labels.json"
    manifest_path = output_dir / "manifest.json"

    print(f"Loading PyTorch checkpoint from {model_dir} ...")
    model = AutoModelForAudioClassification.from_pretrained(model_dir)
    model.eval()
    model.to("cpu")

    # Export canonical id2label mapping
    id2label = {str(k): str(v) for k, v in model.config.id2label.items()}
    labels_path.write_text(json.dumps(id2label, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    wrapper = LogitsWrapper(model).eval()
    dummy_input = torch.randn(1, SAMPLE_RATE * window_seconds, dtype=torch.float32)

    print(f"Exporting ONNX FP32 (opset={opset}) to {fp32_path} ...")
    export_kwargs: dict[str, object] = {
        "input_names": ["input_values"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_values": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # Force legacy TorchScript exporter on newer PyTorch versions for maximum ORT compatibility
    if "dynamo" in torch.onnx.export.__code__.co_varnames:
        export_kwargs["dynamo"] = False

    with torch.inference_mode():
        torch.onnx.export(wrapper, (dummy_input,), str(fp32_path), **export_kwargs)  # type: ignore[arg-type]

    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    # Pre-process graph (symbolic shape inference & optimization) before dynamic quantization
    print("Running ONNX Runtime quantization pre-processing ...")
    quant_pre_process(
        input_model_path=str(fp32_path),
        output_model_path=str(prep_path),
        skip_symbolic_shape=False,
    )

    ops = quantize_ops if quantize_ops is not None else ["MatMul", "Gemm"]
    print(f"Quantizing to INT8 dynamically (op_types={ops}) -> {int8_path} ...")
    quantize_dynamic(
        model_input=str(prep_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=ops,
    )

    if prep_path.exists():
        prep_path.unlink()

    fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_size_mb = int8_path.stat().st_size / (1024 * 1024)
    reduction_pct = (1.0 - int8_size_mb / fp32_size_mb) * 100.0

    manifest: dict[str, object] = {
        "model_architecture": "HubertForSequenceClassification (DistilHuBERT)",
        "num_labels": len(id2label),
        "sample_rate": SAMPLE_RATE,
        "window_seconds": window_seconds,
        "opset_version": opset,
        "quantize_op_types": ops,
        "files": {
            "model_fp32.onnx": {
                "size_bytes": fp32_path.stat().st_size,
                "sha256": sha256_file(fp32_path),
            },
            "model_int8.onnx": {
                "size_bytes": int8_path.stat().st_size,
                "sha256": sha256_file(int8_path),
            },
            "labels.json": {
                "size_bytes": labels_path.stat().st_size,
                "sha256": sha256_file(labels_path),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Exported FP32 : {fp32_size_mb:.2f} MiB ({fp32_path})")
    print(f"Exported INT8 : {int8_size_mb:.2f} MiB ({int8_path}, -{reduction_pct:.1f}%)")
    print(f"Exported labels: {labels_path} ({len(id2label)} genres)")
    print(f"Wrote manifest : {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DistilHuBERT to ONNX FP32 and INT8.")
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="PyTorch checkpoint directory"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Output dir")
    parser.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--quantize-ops",
        type=str,
        default="MatMul,Gemm",
        help="Comma-separated ONNX op types for dynamic INT8 quantization (e.g. MatMul,Gemm)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ops_list = [op.strip() for op in args.quantize_ops.split(",") if op.strip()]
    export_and_quantize(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        window_seconds=args.window_seconds,
        opset=args.opset,
        quantize_ops=ops_list,
    )
