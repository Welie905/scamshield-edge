"""W2 Empirical Calibration: Evaluate CommunityForensics FP16 and DeepFake-v2 FP16/INT8 on 20 labeled faces."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.deepfake_engine import MODELS_DIR, OnnxForensicClassifier


def evaluate_model(model_dir: Path, filename: str, samples: list[tuple[Path, int]]) -> None:
    clf = OnnxForensicClassifier(model_dir, filename, prefer_gpu=True)
    fake_scores = []
    real_scores = []
    latencies = []
    for path, is_fake in samples:
        im = Image.open(path)
        res = clf.predict(im)
        latencies.append(res["latency_ms"])
        if is_fake:
            fake_scores.append(res["fake_prob"])
        else:
            real_scores.append(res["fake_prob"])

    mean_fake = float(np.mean(fake_scores))
    mean_real = float(np.mean(real_scores))

    # Accuracy assuming high score = Fake
    acc_direct = (
        sum(s >= 0.5 for s in fake_scores) + sum(s < 0.5 for s in real_scores)
    ) / len(samples)
    # Accuracy assuming low score = Fake (inverted polarity check)
    acc_inverted = (
        sum(s < 0.5 for s in fake_scores) + sum(s >= 0.5 for s in real_scores)
    ) / len(samples)

    print(
        f"{model_dir.name}/{filename:15s} | "
        f"mean(FAKE)={mean_fake:.4f} vs mean(REAL)={mean_real:.4f} | "
        f"acc@0.5={acc_direct*100:5.1f}% (inverted={acc_inverted*100:5.1f}%) | "
        f"avg_ms={np.mean(latencies):.2f}"
    )
    del clf
    gc.collect()


def main() -> None:
    val_dir = ROOT / "tests" / "samples" / "val20"
    samples: list[tuple[Path, int]] = []
    for p in sorted(val_dir.glob("*.jpg")):
        # Hemg/deepfake-and-real-images: lbl0 = Fake, lbl1 = Real
        is_fake = 1 if "_lbl0" in p.name else 0
        samples.append((p, is_fake))

    print(f"Loaded {len(samples)} labeled samples ({sum(x[1] for x in samples)} Fake, {sum(1-x[1] for x in samples)} Real)")
    evaluate_model(MODELS_DIR / "community_forensics", "model_fp16.onnx", samples)
    evaluate_model(MODELS_DIR / "deepfake_v2", "model_fp16.onnx", samples)
    evaluate_model(MODELS_DIR / "deepfake_v2", "model_int8.onnx", samples)


if __name__ == "__main__":
    main()
