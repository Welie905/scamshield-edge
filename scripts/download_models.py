"""Download and verify open-source ONNX models for ScamShield Edge (W2 Vision Stack)."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

REPOS = [
    "onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX",
    "onnx-community/Deep-Fake-Detector-v2-Model-ONNX",
    "opencv/face_detection_yunet",
]


def fetch_repo_tree(repo: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge/0.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_all() -> None:
    for repo in REPOS:
        print(f"\n=== {repo} ===")
        for item in fetch_repo_tree(repo):
            if item.get("type") == "file":
                size_mb = item.get("size", 0) / (1024 * 1024)
                print(f"  {item['path']:45s} {size_mb:7.2f} MB")


def download_file(repo: str, remote_path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [SKIP] {dest.relative_to(ROOT)} ({dest.stat().st_size / (1024*1024):.2f} MB)")
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{remote_path}"
    print(f"  [GET ] {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge/0.2"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            fh.write(chunk)
    print(f"  [DONE] {dest.relative_to(ROOT)} ({dest.stat().st_size / (1024*1024):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="List available ONNX files on Hugging Face")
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


if __name__ == "__main__":
    main()
