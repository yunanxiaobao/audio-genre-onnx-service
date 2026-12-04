"""Benchmark PyTorch FP32 vs ONNX FP32 vs ONNX INT8 on CPU (size, latency, numerical parity)."""

from __future__ import annotations

import argparse
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from transformers import AutoModelForAudioClassification

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    size_mib: float
    avg_ms: float
    p50_ms: float
    p95_ms: float
    max_abs_logit_diff: float
    mean_abs_prob_diff: float
    cosine_sim: float
    top1_match_pct: float
    top5_overlap_pct: float


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_synthetic_waveforms(count: int, window_seconds: int, seed: int = 42) -> list[np.ndarray]:
    """Generate deterministic diverse 16 kHz audio-like waveforms (chords, sweeps, rhythms)."""
    rng = np.random.default_rng(seed)
    n_samples = SAMPLE_RATE * window_seconds
    t = np.linspace(0.0, float(window_seconds), n_samples, endpoint=False, dtype=np.float32)
    waveforms: list[np.ndarray] = []

    for i in range(count):
        base_freq = float(rng.uniform(80.0, 660.0))
        harmonics = (
            0.5 * np.sin(2.0 * np.pi * base_freq * t)
            + 0.3 * np.sin(2.0 * np.pi * (base_freq * 1.5) * t + 0.4)
            + 0.2 * np.sin(2.0 * np.pi * (base_freq * 2.0) * t + 1.1)
        )
        # Amplitude envelope / rhythm modulation
        bpm_hz = float(rng.uniform(1.0, 3.5))
        envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * bpm_hz * t)
        noise = rng.normal(0.0, 0.05 + 0.02 * (i % 4), size=n_samples)
        y = (harmonics * envelope + noise).astype(np.float32)
        # Normalize peak to ~0.5 for realistic loudness
        peak = float(np.max(np.abs(y))) + 1e-9
        waveforms.append((y / peak * 0.5).astype(np.float32))

    return waveforms


def load_audio_dir(audio_dir: Path, window_seconds: int) -> list[np.ndarray]:
    """Load wav/flac/ogg clips from a directory and center-crop/pad to window_seconds."""
    target_len = SAMPLE_RATE * window_seconds
    waveforms: list[np.ndarray] = []
    for path in sorted(audio_dir.iterdir()):
        if path.suffix.lower() not in {".wav", ".flac", ".ogg"}:
            continue
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        if len(y) >= target_len:
            start = (len(y) - target_len) // 2
            y = y[start : start + target_len]
        else:
            padded = np.zeros(target_len, dtype=np.float32)
            padded[: len(y)] = y
            y = padded
        waveforms.append(y.astype(np.float32))
    return waveforms


def dir_model_size_mib(model_dir: Path) -> float:
    safetensors = model_dir / "model.safetensors"
    if safetensors.exists():
        return safetensors.stat().st_size / (1024 * 1024)
    pytorch_bin = model_dir / "pytorch_model.bin"
    if pytorch_bin.exists():
        return pytorch_bin.stat().st_size / (1024 * 1024)
    return 0.0


def build_ort_session(model_path: Path, num_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def compute_parity(
    ref_logits: list[np.ndarray], cand_logits: list[np.ndarray]
) -> tuple[float, float, float, float, float]:
    max_diffs: list[float] = []
    prob_maes: list[float] = []
    cos_sims: list[float] = []
    top1_hits = 0
    top5_overlaps: list[float] = []

    for ref, cand in zip(ref_logits, cand_logits, strict=True):
        max_diffs.append(float(np.max(np.abs(ref - cand))))
        prob_maes.append(float(np.mean(np.abs(sigmoid(ref) - sigmoid(cand)))))
        denom = float(np.linalg.norm(ref) * np.linalg.norm(cand)) + 1e-12
        cos_sims.append(float(np.dot(ref, cand) / denom))

        ref_top5 = set(np.argsort(ref)[::-1][:5].tolist())
        cand_top5 = set(np.argsort(cand)[::-1][:5].tolist())
        if int(np.argmax(ref)) == int(np.argmax(cand)):
            top1_hits += 1
        top5_overlaps.append(len(ref_top5 & cand_top5) / 5.0 * 100.0)

    n = len(ref_logits)
    return (
        max(max_diffs),
        float(np.mean(prob_maes)),
        float(np.mean(cos_sims)),
        top1_hits / n * 100.0,
        float(np.mean(top5_overlaps)),
    )


def run_benchmark(
    model_dir: Path,
    artifacts_dir: Path,
    num_threads: int,
    window_seconds: int,
    warmup_runs: int,
    timed_runs: int,
    audio_dir: Path | None,
    report_path: Path,
) -> list[BenchmarkResult]:
    torch.set_num_threads(num_threads)

    if audio_dir is not None and audio_dir.exists():
        waveforms = load_audio_dir(audio_dir, window_seconds)
        data_source = f"Real audio directory ({len(waveforms)} clips from `{audio_dir}`)"
    else:
        waveforms = make_synthetic_waveforms(
            count=max(timed_runs, 16), window_seconds=window_seconds
        )
        data_source = (
            f"Deterministic synthetic audio ({len(waveforms)} x {window_seconds}s @ 16 kHz); "
            "MTG-Jamendo dataset Accuracy/Macro-F1 pending external validation set"
        )

    print(
        f"Benchmarking with {len(waveforms)} waveforms "
        f"(threads={num_threads}, warmup={warmup_runs}, runs={timed_runs}) ..."
    )

    # 1. PyTorch FP32
    pt_model = AutoModelForAudioClassification.from_pretrained(model_dir).to("cpu").eval()
    with torch.inference_mode():
        for i in range(warmup_runs):
            x = torch.from_numpy(waveforms[i % len(waveforms)]).unsqueeze(0)
            _ = pt_model(input_values=x).logits

        pt_latencies: list[float] = []
        pt_logits: list[np.ndarray] = []
        for i in range(timed_runs):
            x = torch.from_numpy(waveforms[i % len(waveforms)]).unsqueeze(0)
            t0 = time.perf_counter()
            out = pt_model(input_values=x).logits.numpy()[0]
            pt_latencies.append((time.perf_counter() - t0) * 1000.0)
            pt_logits.append(out)

    pt_result = BenchmarkResult(
        name="PyTorch FP32 (CPU)",
        size_mib=dir_model_size_mib(model_dir),
        avg_ms=float(np.mean(pt_latencies)),
        p50_ms=float(np.percentile(pt_latencies, 50)),
        p95_ms=float(np.percentile(pt_latencies, 95)),
        max_abs_logit_diff=0.0,
        mean_abs_prob_diff=0.0,
        cosine_sim=1.0,
        top1_match_pct=100.0,
        top5_overlap_pct=100.0,
    )

    results = [pt_result]

    # 2. ONNX FP32 and INT8
    candidates = [
        ("ONNX FP32 (CPU)", artifacts_dir / "model_fp32.onnx"),
        ("ONNX INT8 Dynamic (CPU)", artifacts_dir / "model_int8.onnx"),
    ]
    for label, onnx_path in candidates:
        if not onnx_path.exists():
            print(f"Skipping {label}: {onnx_path} not found")
            continue
        sess = build_ort_session(onnx_path, num_threads)
        input_name = sess.get_inputs()[0].name

        for i in range(warmup_runs):
            x_np = waveforms[i % len(waveforms)][None, :]
            _ = sess.run(None, {input_name: x_np})

        latencies: list[float] = []
        logits_list: list[np.ndarray] = []
        for i in range(timed_runs):
            x_np = waveforms[i % len(waveforms)][None, :]
            t0 = time.perf_counter()
            out = sess.run(None, {input_name: x_np})[0][0]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            logits_list.append(out)

        max_diff, prob_mae, cos_sim, top1_pct, top5_pct = compute_parity(pt_logits, logits_list)
        results.append(
            BenchmarkResult(
                name=label,
                size_mib=onnx_path.stat().st_size / (1024 * 1024),
                avg_ms=float(np.mean(latencies)),
                p50_ms=float(np.percentile(latencies, 50)),
                p95_ms=float(np.percentile(latencies, 95)),
                max_abs_logit_diff=max_diff,
                mean_abs_prob_diff=prob_mae,
                cosine_sim=cos_sim,
                top1_match_pct=top1_pct,
                top5_overlap_pct=top5_pct,
            )
        )

    write_report(
        results=results,
        report_path=report_path,
        num_threads=num_threads,
        window_seconds=window_seconds,
        timed_runs=timed_runs,
        data_source=data_source,
    )
    return results


def write_report(
    results: list[BenchmarkResult],
    report_path: Path,
    num_threads: int,
    window_seconds: int,
    timed_runs: int,
    data_source: str,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_count = os.cpu_count() or 1
    lines = [
        "# CPU Inference Benchmark Report",
        "",
        "## Test Environment",
        "",
        f"- **Platform**: `{platform.system()} {platform.release()} ({platform.machine()})`",
        f"- **Logical CPUs**: `{cpu_count}` (benchmark pinned to `{num_threads}` intra-op threads)",
        f"- **Python**: `{platform.python_version()}`",
        f"- **PyTorch**: `{torch.__version__}` (CPU wheel)",
        f"- **ONNX Runtime**: `{ort.__version__}` (`CPUExecutionProvider`)",
        (
            f"- **Input shape**: `(1, {SAMPLE_RATE * window_seconds})` "
            f"({window_seconds}s @ 16 kHz mono float32)"
        ),
        f"- **Runs**: `{timed_runs}` timed runs per runtime (after warmup)",
        f"- **Input data**: {data_source}",
        "",
        "## Results (Measured)",
        "",
        (
            "| Runtime | Model Size (MiB) | Avg Latency (ms) | P50 (ms) | P95 (ms) "
            "| Max Logit Diff | Sigmoid Prob MAE | Cosine Sim | Top-1 Match | Top-5 Overlap |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.size_mib:.2f} | {r.avg_ms:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} "
            f"| {r.max_abs_logit_diff:.6f} | {r.mean_abs_prob_diff:.6f} | {r.cosine_sim:.6f} "
            f"| {r.top1_match_pct:.1f}% | {r.top5_overlap_pct:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Notes & Limitations",
            "",
            (
                "- **Quantization scope**: Dynamic INT8 quantization targets `MatMul` and `Gemm` "
                "(Transformer linear projections and classification head) while leaving the "
                "7-layer 1D Conv feature extractor in FP32."
            ),
            (
                "- **Dataset Accuracy / Macro-F1**: Pending (requires external MTG-Jamendo "
                "labeled validation audio subset, which is not bundled in this repository)."
            ),
            (
                "- **Reproduce**: `uv run --extra export python scripts/benchmark.py "
                "--model-dir artifacts/pytorch_checkpoint --artifacts-dir artifacts`"
            ),
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nBenchmark report written to {report_path}\n")
    start_idx = lines.index("## Results (Measured)")
    print("\n".join(lines[start_idx : start_idx + 4 + len(results)]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX FP32 vs ONNX INT8.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--window-seconds", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=Path("docs/benchmarks.md"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        model_dir=args.model_dir,
        artifacts_dir=args.artifacts_dir,
        num_threads=args.threads,
        window_seconds=args.window_seconds,
        warmup_runs=args.warmup,
        timed_runs=args.runs,
        audio_dir=args.audio_dir,
        report_path=args.report,
    )
