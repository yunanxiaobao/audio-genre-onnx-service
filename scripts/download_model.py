"""Download ONNX model artifacts from a remote base URL and verify SHA-256 checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = os.getenv(
    "AUDIO_CLF_MODEL_BASE_URL",
    "https://github.com/yunanxiaobao/audio-genre-onnx-service/releases/download/v1.0.0",
)
DEFAULT_MANIFEST_PATH = Path("config/model_manifest.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256:
        actual = sha256_file(dest)
        if actual == expected_sha256:
            print(f"[OK] {dest} already exists and matches SHA-256.")
            return
        print(f"[WARN] {dest} checksum mismatch (got {actual[:12]}...), re-downloading.")

    print(f"Downloading {url} -> {dest} ...")
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "audio-clf-downloader/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        actual = sha256_file(tmp_path)
        if expected_sha256 and actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
            )
        tmp_path.replace(dest)
        print(f"[OK] Saved {dest} (sha256={actual[:16]}...)")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_checksums(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = data.get("files", {})
    return {name: info["sha256"] for name, info in files.items() if "sha256" in info}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ONNX model and labels.json with SHA-256 verification."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=("Base URL hosting model_int8.onnx and labels.json (default: GitHub Release v1.0.0)"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model-file", type=str, default="model_int8.onnx")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args()

    if not args.base_url:
        raise SystemExit(
            "Error: --base-url (or AUDIO_CLF_MODEL_BASE_URL) is required.\n"
            "Example (GitHub Release v1.0.0):\n"
            "  uv run python scripts/download_model.py "
            "--base-url https://github.com/yunanxiaobao/audio-genre-onnx-service/releases/download/v1.0.0\n"
            "Or export locally from the PyTorch checkpoint:\n"
            "  make export"
        )

    base_url = args.base_url.rstrip("/")
    checksums = {} if args.skip_checksum else load_checksums(args.manifest)

    for filename in (args.model_file, "labels.json"):
        download_file(
            url=f"{base_url}/{filename}",
            dest=args.output_dir / filename,
            expected_sha256=checksums.get(filename),
        )


if __name__ == "__main__":
    main()
