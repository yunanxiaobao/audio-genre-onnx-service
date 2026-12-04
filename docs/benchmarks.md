# CPU Inference Benchmark Report

## Test Environment

- **Platform**: `Linux 6.18.58.1-microsoft-standard-WSL2 (x86_64)`
- **Logical CPUs**: `16` (benchmark pinned to `2` intra-op threads)
- **Python**: `3.11.18`
- **PyTorch**: `2.15.0+cpu` (CPU wheel)
- **ONNX Runtime**: `1.32.0` (`CPUExecutionProvider`)
- **Input shape**: `(1, 128000)` (8s @ 16 kHz mono float32)
- **Runs**: `20` timed runs per runtime (after warmup)
- **Input data**: 20 real multi-genre music clips from GTZAN (`sanchit-gandhi/gtzan`, 10 genres x 2 tracks, 30s @ 22.05 kHz WAV)

## Results (Measured)

| Runtime | Model Size (MiB) | Avg Latency (ms) | P50 (ms) | P95 (ms) | Max Logit Diff | Sigmoid Prob MAE | Cosine Sim | Top-1 Match | Top-5 Overlap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (CPU) | 90.40 | 298.08 | 296.42 | 312.27 | 0.000000 | 0.000000 | 1.000000 | 100.0% | 100.0% |
| ONNX FP32 (CPU) | 90.46 | 275.51 | 269.87 | 295.33 | 0.000021 | 0.000000 | 1.000000 | 100.0% | 100.0% |
| ONNX INT8 Dynamic (CPU) | 48.28 | 255.58 | 253.91 | 267.83 | 0.301520 | 0.001724 | 0.999942 | 100.0% | 96.0% |

## Notes & Limitations

- **Quantization scope**: Dynamic INT8 quantization targets `MatMul` and `Gemm` (Transformer linear projections and classification head) while leaving the 7-layer 1D Conv feature extractor in FP32.
- **Dataset Accuracy / Macro-F1**: Pending (requires external MTG-Jamendo labeled validation audio subset, which is not bundled in this repository).
- **Reproduce**: `uv run --extra export python scripts/benchmark.py --model-dir artifacts/pytorch_checkpoint --artifacts-dir artifacts`

## End-to-End Parity (Preprocessing Swap + Quantization)

- **Baseline**: Legacy `librosa.load(sr=16000, mono=True)` + `AutoFeatureExtractor` + PyTorch FP32
- **Candidate preprocessing**: `soundfile` + `soxr.resample(quality='HQ')` + `numpy` (zero PyTorch/librosa/scipy)
- **Evaluation clips**: 20 real multi-genre music clips from GTZAN (`sanchit-gandhi/gtzan`, 10 genres x 2 tracks, 30s @ 22.05 kHz WAV)

| Pipeline vs Legacy Baseline | Waveform MAE | Max Logit Diff | Sigmoid Prob MAE | Cosine Sim | Top-1 Match | Top-3 Overlap | Top-5 Overlap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soundfile + soxr + ONNX FP32 (vs legacy librosa + PyTorch FP32) | 0.00e+00 | 0.000021 | 0.000000 | 1.000000 | 100.0% | 100.0% | 100.0% |
| soundfile + soxr + ONNX INT8 (full production E2E vs legacy) | 0.00e+00 | 0.301520 | 0.001724 | 0.999942 | 100.0% | 95.0% | 96.0% |

- **Reproduce**: `uv run --extra export python scripts/verify_e2e_parity.py --model-dir artifacts/pytorch_checkpoint --artifacts-dir artifacts` (add `--audio-dir /path/to/clips` for real music files).
