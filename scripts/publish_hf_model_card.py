"""Publish `scamshield_meta_fusion.onnx` and its Model Card to your own Hugging Face account.

Usage (requires `pip install huggingface_hub` and a write token in `HF_TOKEN`):
    set HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
    .venv\\Scripts\\python.exe scripts\\publish_hf_model_card.py --repo Welie905/scamshield-meta-fusion-onnx

Once published, pass your repo URL when generating submission documents:
    .venv\\Scripts\\python.exe scripts\\build_submission_docs.py --hf-url https://huggingface.co/Welie905/scamshield-meta-fusion-onnx
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload ScamShield Meta-Fusion ONNX & Model Card to Hugging Face Hub.")
    parser.add_argument("--repo", default="Welie905/scamshield-meta-fusion-onnx", help="Target Hugging Face repo_id (<username>/<model-name>)")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN", ""), help="Hugging Face Write Token (or set HF_TOKEN env var)")
    args = parser.parse_args()

    if not args.token:
        print("[ERROR] Missing Hugging Face Write Token. Set `HF_TOKEN=hf_...` or pass `--token hf_...`.")
        sys.exit(1)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[ERROR] `huggingface_hub` is not installed. Run: uv pip install --python .venv\\Scripts\\python.exe huggingface_hub")
        sys.exit(1)

    api = HfApi(token=args.token)
    print(f"Creating / verifying Hugging Face model repository: {args.repo} ...")
    api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True)

    uploads = [
        (MODELS_DIR / "HF_MODEL_CARD_README.md", "README.md"),
        (MODELS_DIR / "scamshield_meta_fusion.onnx", "scamshield_meta_fusion.onnx"),
        (MODELS_DIR / "scamshield_meta_fusion_config.json", "scamshield_meta_fusion_config.json"),
    ]
    for local_path, path_in_repo in uploads:
        assert local_path.exists(), f"Missing {local_path}"
        print(f"  Uploading {local_path.name} -> {args.repo}/{path_in_repo} ...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=args.repo,
            repo_type="model",
        )

    print(f"\n[SUCCESS] Published to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
