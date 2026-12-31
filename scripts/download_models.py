"""Download and verify open-source ONNX models for ScamShield Edge (v2.4 Atomic Downloader)."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

REPOS = [
    "onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX",
    "onnx-community/Deep-Fake-Detector-v2-Model-ONNX",
    "ai8shiro/deepfake-audio-wav2vec2-ONNX",
    "opencv/face_detection_yunet",
]

REQUIRED_MODELS: list[tuple[str, str, str, int, bool]] = [
    ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", "yunet/face_detection_yunet_2023mar.onnx", 100_000, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "config.json", "deepfake_v2/config.json", 128, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "preprocessor_config.json", "deepfake_v2/preprocessor_config.json", 128, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "onnx/model_fp16.onnx", "deepfake_v2/model_fp16.onnx", 50_000_000, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "onnx/model_int8.onnx", "deepfake_v2/model_int8.onnx", 20_000_000, True),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "config.json", "community_forensics/config.json", 128, False),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "preprocessor_config.json", "community_forensics/preprocessor_config.json", 128, False),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "onnx/model_fp16.onnx", "community_forensics/model_fp16.onnx", 20_000_000, False),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "config.json", "audio_deepfake/config.json", 128, False),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "preprocessor_config.json", "audio_deepfake/preprocessor_config.json", 64, False),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "onnx/model_fp16.onnx", "audio_deepfake/model_fp16.onnx", 50_000_000, False),
    ("Xenova/multilingual-e5-small", "onnx/model_int8.onnx", "text_semantic/model_int8.onnx", 100_000_000, False),
    ("Xenova/multilingual-e5-small", "tokenizer.json", "text_semantic/tokenizer.json", 10_000_000, False),
]


def fetch_repo_tree(repo: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge/2.4"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_all() -> None:
    for repo in REPOS:
        print(f"\n=== {repo} ===")
        for item in fetch_repo_tree(repo):
            if item.get("type") == "file":
                size_mb = item.get("size", 0) / (1024 * 1024)
                print(f"  {item['path']:45s} {size_mb:7.2f} MB")


def download_file(repo: str, remote_path: str, dest: Path, min_valid_bytes: int = 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_valid_bytes:
        print(f"  [SKIP] {dest.relative_to(ROOT)} ({dest.stat().st_size / (1024*1024):.2f} MB)")
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{remote_path}"
    part_path = dest.with_suffix(dest.suffix + ".part")
    print(f"  [GET ] {url} -> {dest.relative_to(ROOT)}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge/2.4"})
        written = 0
        expected = 0
        with urllib.request.urlopen(req, timeout=180) as resp, open(part_path, "wb") as fh:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                expected = int(cl)
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        if expected > 0 and written != expected:
            raise IOError(f"Incomplete download: expected {expected} B, got {written} B")
        if written < min_valid_bytes:
            raise IOError(f"Downloaded file too small: {written} B < {min_valid_bytes} B")
        os.replace(part_path, dest)
        print(f"  [DONE] {dest.relative_to(ROOT)} ({dest.stat().st_size / (1024*1024):.2f} MB)")
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def ensure_all() -> None:
    print("=== Ensuring all required ScamShield Edge offline ONNX models ===")
    for repo, remote_path, local_rel, min_b, is_optional in REQUIRED_MODELS:
        dest = MODELS_DIR / local_rel
        try:
            download_file(repo, remote_path, dest, min_valid_bytes=min_b)
        except Exception as exc:
            if is_optional and (dest.parent / "model_fp16.onnx").exists():
                print(f"  [WARN] Optional model {local_rel} skipped ({exc}); FP16 fallback available.")
            else:
                raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="List available ONNX files on Hugging Face")
    parser.add_argument("--ensure-all", action="store_true", help="Download and verify all required ONNX models")
    parser.add_argument("--download", nargs="*", help="Download specific repo:remote_path=local_rel entries")
    args = parser.parse_args()

    if args.list:
        list_all()
        return

    if args.download:
        for spec in args.download:
            repo_and_remote, local_rel = spec.split("=", 1)
            repo, remote_path = repo_and_remote.split(":", 1)
            download_file(repo, remote_path, MODELS_DIR / local_rel)
        return

    ensure_all()


if __name__ == "__main__":
    main()
