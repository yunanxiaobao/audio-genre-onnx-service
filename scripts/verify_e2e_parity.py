"""Verify end-to-end numerical parity between legacy PyTorch+librosa and new soxr+ONNX pipelines.

Explicitly separates:
1. Preprocessing swap drift: (librosa + PyTorch FP32) vs (soundfile + soxr + ONNX FP32)
2. Full end-to-end drift:    (librosa + PyTorch FP32) vs (soundfile + soxr + ONNX INT8)

Run with ``--audio-dir /path/to/10_to_20_songs`` to measure on real music clips, or omit
``--audio-dir`` to run on a deterministic multi-sample-rate (44.1/48/22.05/16 kHz)
stereo/mono WAV/FLAC/OGG test suite.
"""

from __future__ import annotations

import argparse
import io
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from audio_clf.core.preprocessing import preprocess_audio_bytes

SAMPLE_RATE = 16000
WINDOW_SECONDS = 8.0
TARGET_LEN = int(SAMPLE_RATE * WINDOW_SECONDS)


@dataclass(frozen=True)
class ParityMetrics:
    name: str
    waveform_mae: float
    max_logit_diff: float
    sigmoid_prob_mae: float
    cosine_sim: float
    top1_match_pct: float
    top3_overlap_pct: float
    top5_overlap_pct: float


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def legacy_preprocess_bytes(data: bytes, ext: str = ".wav") -> np.ndarray:
    """Replicate legacy preprocessing (librosa -> 16 kHz mono -> 8s center crop/pad)."""
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    except Exception:
        # Fallback via temp file for formats librosa cannot sniff from BytesIO (e.g. MP3)
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            y, _ = librosa.load(tmp.name, sr=SAMPLE_RATE, mono=True)

    y = np.asarray(y, dtype=np.float32)
    if len(y) >= TARGET_LEN:
        start = (len(y) - TARGET_LEN) // 2
        return y[start : start + TARGET_LEN]
    padded = np.zeros(TARGET_LEN, dtype=np.float32)
    padded[: len(y)] = y
    return padded


def synthesize_diverse_encoded_clips(seed: int = 123) -> list[tuple[str, bytes]]:
    """Create 12 encoded clips across 44.1/48/22.05/16 kHz, mono/stereo, WAV/FLAC/OGG, 4-12s."""
    rng = np.random.default_rng(seed)
    specs: list[tuple[int, int, float, str]] = [
        (44100, 2, 10.0, "WAV"),
        (44100, 2, 5.0, "WAV"),
        (48000, 2, 11.0, "WAV"),
        (48000, 1, 6.0, "WAV"),
        (22050, 1, 9.0, "WAV"),
        (16000, 1, 10.0, "WAV"),
        (44100, 2, 8.5, "FLAC"),
        (48000, 2, 4.5, "FLAC"),
        (16000, 2, 9.5, "FLAC"),
        (44100, 2, 10.5, "OGG"),
        (48000, 1, 7.0, "OGG"),
        (22050, 2, 12.0, "WAV"),
    ]
    clips: list[tuple[str, bytes]] = []
    for idx, (sr, channels, dur, fmt) in enumerate(specs):
        n = int(round(sr * dur))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        f0 = float(rng.uniform(90.0, 520.0))
        mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * float(rng.uniform(1.0, 3.0)) * t)
        mono = (
            0.45 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * (f0 * 1.5) * t + 0.3)
            + 0.15 * np.sin(2.0 * np.pi * (f0 * 2.5) * t + 0.9)
        ) * mod + rng.normal(0.0, 0.04, size=n)
        mono = (mono / (float(np.max(np.abs(mono))) + 1e-9) * 0.5).astype(np.float32)

        if channels == 2:
            right = np.roll(mono, shift=17) * 0.85 + rng.normal(0.0, 0.01, size=n).astype(
                np.float32
            )
            audio = np.stack([mono, right], axis=1)
        else:
            audio = mono

        buf = io.BytesIO()
        sf.write(buf, audio, sr, format=fmt)
        ext = f".{fmt.lower()}"
        clips.append((f"synth_{idx:02d}_{sr}hz_{channels}ch_{dur:.1f}s{ext}", buf.getvalue()))
    return clips


def load_real_audio_clips(audio_dir: Path) -> list[tuple[str, bytes]]:
    """Load WAV/FLAC/OGG clips from disk for real-audio end-to-end parity evaluation."""
    allowed = {".wav", ".flac", ".ogg"}
    clips: list[tuple[str, bytes]] = []
    for path in sorted(audio_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in allowed:
            clips.append((path.name, path.read_bytes()))
    if not clips:
        raise ValueError(f"No WAV/FLAC/OGG files found in {audio_dir}")
    return clips


def build_session(model_path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def evaluate_parity(
    name: str,
    ref_waves: list[np.ndarray],
    cand_waves: list[np.ndarray],
    ref_logits: list[np.ndarray],
    cand_logits: list[np.ndarray],
) -> ParityMetrics:
    wave_maes = [
        float(np.mean(np.abs(rw - cw))) for rw, cw in zip(ref_waves, cand_waves, strict=True)
    ]
    max_diffs: list[float] = []
    prob_maes: list[float] = []
    cos_sims: list[float] = []
    top1_hits = 0
    top3_overlaps: list[float] = []
    top5_overlaps: list[float] = []

    for ref, cand in zip(ref_logits, cand_logits, strict=True):
        max_diffs.append(float(np.max(np.abs(ref - cand))))
        prob_maes.append(float(np.mean(np.abs(sigmoid(ref) - sigmoid(cand)))))
        denom = float(np.linalg.norm(ref) * np.linalg.norm(cand)) + 1e-12
        cos_sims.append(float(np.dot(ref, cand) / denom))

        if int(np.argmax(ref)) == int(np.argmax(cand)):
            top1_hits += 1
        ref_t3 = set(np.argsort(ref)[::-1][:3].tolist())
        cand_t3 = set(np.argsort(cand)[::-1][:3].tolist())
        top3_overlaps.append(len(ref_t3 & cand_t3) / 3.0 * 100.0)

        ref_t5 = set(np.argsort(ref)[::-1][:5].tolist())
        cand_t5 = set(np.argsort(cand)[::-1][:5].tolist())
        top5_overlaps.append(len(ref_t5 & cand_t5) / 5.0 * 100.0)

    n = len(ref_logits)
    return ParityMetrics(
        name=name,
        waveform_mae=float(np.mean(wave_maes)),
        max_logit_diff=max(max_diffs),
        sigmoid_prob_mae=float(np.mean(prob_maes)),
        cosine_sim=float(np.mean(cos_sims)),
        top1_match_pct=top1_hits / n * 100.0,
        top3_overlap_pct=float(np.mean(top3_overlaps)),
        top5_overlap_pct=float(np.mean(top5_overlaps)),
    )


def run_parity(
    model_dir: Path,
    artifacts_dir: Path,
    audio_dir: Path | None,
    threads: int,
    max_audio_seconds: float,
) -> tuple[str, list[ParityMetrics]]:
    torch.set_num_threads(threads)
    if audio_dir is not None:
        clips = load_real_audio_clips(audio_dir)
        source_desc = f"{len(clips)} real audio clips from `{audio_dir}` (WAV/FLAC/OGG)"
    else:
        clips = synthesize_diverse_encoded_clips()
        source_desc = (
            f"{len(clips)} encoded synthetic clips across 44.1/48/22.05/16 kHz, "
            "mono/stereo, WAV/FLAC/OGG (4.5s–12.0s)"
        )

    feat_ext = AutoFeatureExtractor.from_pretrained(model_dir)
    pt_model = AutoModelForAudioClassification.from_pretrained(model_dir).to("cpu").eval()
    sess_fp32 = build_session(artifacts_dir / "model_fp32.onnx", threads)
    sess_int8 = build_session(artifacts_dir / "model_int8.onnx", threads)
    in_fp32 = sess_fp32.get_inputs()[0].name
    in_int8 = sess_int8.get_inputs()[0].name

    ref_waves: list[np.ndarray] = []
    new_waves: list[np.ndarray] = []
    ref_logits: list[np.ndarray] = []
    fp32_e2e_logits: list[np.ndarray] = []
    int8_e2e_logits: list[np.ndarray] = []

    for filename, raw_bytes in clips:
        ext = Path(filename).suffix.lower() or ".wav"
        y_legacy = legacy_preprocess_bytes(raw_bytes, ext=ext)
        proc_new = preprocess_audio_bytes(
            raw_bytes,
            target_sr=SAMPLE_RATE,
            window_seconds=WINDOW_SECONDS,
            max_audio_seconds=max_audio_seconds,
            min_rms_db=-60.0,
        )
        y_new = proc_new.features[0]

        pt_inputs = feat_ext(
            y_legacy, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding="do_not_pad"
        )
        with torch.inference_mode():
            pt_out = pt_model(**pt_inputs).logits.numpy()[0]

        fp32_out = sess_fp32.run(None, {in_fp32: proc_new.features})[0][0]
        int8_out = sess_int8.run(None, {in_int8: proc_new.features})[0][0]

        ref_waves.append(y_legacy)
        new_waves.append(y_new)
        ref_logits.append(pt_out)
        fp32_e2e_logits.append(fp32_out)
        int8_e2e_logits.append(int8_out)

    metrics = [
        evaluate_parity(
            "soundfile + soxr + ONNX FP32 (vs legacy librosa + PyTorch FP32)",
            ref_waves,
            new_waves,
            ref_logits,
            fp32_e2e_logits,
        ),
        evaluate_parity(
            "soundfile + soxr + ONNX INT8 (full production E2E vs legacy)",
            ref_waves,
            new_waves,
            ref_logits,
            int8_e2e_logits,
        ),
    ]
    return source_desc, metrics


def format_markdown_section(source_desc: str, metrics: list[ParityMetrics]) -> str:
    lines = [
        "## End-to-End Parity (Preprocessing Swap + Quantization)",
        "",
        (
            "- **Baseline**: Legacy `librosa.load(sr=16000, mono=True)` + "
            "`AutoFeatureExtractor` + PyTorch FP32"
        ),
        (
            "- **Candidate preprocessing**: `soundfile` + `soxr.resample(quality='HQ')` + "
            "`numpy` (zero PyTorch/librosa/scipy)"
        ),
        f"- **Evaluation clips**: {source_desc}",
        "",
        (
            "| Pipeline vs Legacy Baseline | Waveform MAE | Max Logit Diff | Sigmoid Prob MAE "
            "| Cosine Sim | Top-1 Match | Top-3 Overlap | Top-5 Overlap |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| {m.name} | {m.waveform_mae:.2e} | {m.max_logit_diff:.6f} "
            f"| {m.sigmoid_prob_mae:.6f} | {m.cosine_sim:.6f} | {m.top1_match_pct:.1f}% "
            f"| {m.top3_overlap_pct:.1f}% | {m.top5_overlap_pct:.1f}% |"
        )
    lines.extend(
        [
            "",
            (
                "- **Reproduce**: `uv run --extra export python scripts/verify_e2e_parity.py "
                "--model-dir artifacts/pytorch_checkpoint --artifacts-dir artifacts` "
                "(add `--audio-dir /path/to/clips` for real music files)."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify end-to-end preprocessing + ONNX parity.")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/pytorch_checkpoint"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-audio-seconds", type=float, default=300.0)
    parser.add_argument(
        "--update-report",
        type=Path,
        default=None,
        help="Optional Markdown file (e.g. docs/benchmarks.md) to append/update E2E parity section",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    desc, results = run_parity(
        model_dir=args.model_dir,
        artifacts_dir=args.artifacts_dir,
        audio_dir=args.audio_dir,
        threads=args.threads,
        max_audio_seconds=args.max_audio_seconds,
    )
    md = format_markdown_section(desc, results)
    print(md)
    if args.update_report is not None and args.update_report.exists():
        existing = args.update_report.read_text(encoding="utf-8")
        marker = "## End-to-End Parity (Preprocessing Swap + Quantization)"
        if marker in existing:
            existing = existing[: existing.index(marker)].rstrip() + "\n\n"
        else:
            existing = existing.rstrip() + "\n\n"
        args.update_report.write_text(existing + md, encoding="utf-8")
        print(f"Updated {args.update_report}")
