"""W2 Quantitative Benchmark: Compare FP32/FP16/INT8 latency, VRAM, size & accuracy on RTX 3050."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.deepfake_engine import MODELS_DIR, OnnxForensicClassifier
from backend.gpu_monitor import get_hardware_snapshot


def load_val20() -> list[tuple[Path, int]]:
    val_dir = ROOT / "tests" / "samples" / "val20"
    samples: list[tuple[Path, int]] = []
    for p in sorted(val_dir.glob("*.jpg")):
        is_fake = 1 if "_lbl0" in p.name else 0
        samples.append((p, is_fake))
    return samples


def bench_variant(
    model_dir: Path,
    filename: str,
    prefer_gpu: bool,
    samples: list[tuple[Path, int]],
    fake_index_override: int | None = None,
    runs: int = 12,
) -> dict:
    hw_before = get_hardware_snapshot()
    clf = OnnxForensicClassifier(
        model_dir,
        filename,
        prefer_gpu=prefer_gpu,
        fake_index_override=fake_index_override,
    )
    sample_img = Image.open(samples[0][0])
    tensor = clf.preprocess(sample_img)

    latencies: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        clf.session.run(None, {clf.input_name: tensor})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    # Evaluate accuracy on val20 if it's the face specialist
    acc_val20 = None
    if model_dir.name == "deepfake_v2" and samples:
        correct = 0
        for p, is_fake in samples:
            pred = clf.predict(Image.open(p))["fake_prob"] >= 0.50
            if int(pred) == is_fake:
                correct += 1
        acc_val20 = round(correct / len(samples) * 100.0, 1)

    hw_after = get_hardware_snapshot()
    res = {
        "model_dir": model_dir.name,
        "variant": filename,
        "size_mb": clf.file_size_mb,
        "requested_gpu": prefer_gpu,
        "active_provider": clf.active_provider,
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / float(np.mean(latencies)), 1),
        "vram_after_mb": hw_after["vram_used_mb"],
        "vram_delta_mb": round(max(0.0, hw_after["vram_used_mb"] - hw_before["vram_used_mb"]), 1),
        "val20_accuracy_pct": acc_val20,
    }
    del clf
    gc.collect()
    return res


def main() -> None:
    print("=== ScamShield Edge — W2 Real ONNX Quantization & Accuracy Benchmark ===")
    samples = load_val20()
    print(f"Validation samples: {len(samples)} (10 Fake + 10 Real from Hemg/deepfake-and-real-images)")

    configs = [
        (MODELS_DIR / "community_forensics", "model.onnx", False, None),
        (MODELS_DIR / "community_forensics", "model.onnx", True, None),
        (MODELS_DIR / "community_forensics", "model_fp16.onnx", True, None),
        (MODELS_DIR / "community_forensics", "model_int8.onnx", True, None),
        (MODELS_DIR / "deepfake_v2", "model_fp16.onnx", False, 0),
        (MODELS_DIR / "deepfake_v2", "model_fp16.onnx", True, 0),
        (MODELS_DIR / "deepfake_v2", "model_int8.onnx", True, 0),
    ]

    rows: list[dict] = []
    for model_dir, fname, use_gpu, fake_idx in configs:
        tag = "GPU" if use_gpu else "CPU"
        print(f"Testing {model_dir.name}/{fname} [{tag}] ...", flush=True)
        try:
            row = bench_variant(model_dir, fname, use_gpu, samples, fake_index_override=fake_idx)
            rows.append(row)
            acc_str = f" | acc={row['val20_accuracy_pct']}%" if row["val20_accuracy_pct"] is not None else ""
            print(
                f"  -> {row['active_provider']:22s} | {row['size_mb']:6.2f} MB | "
                f"avg {row['avg_latency_ms']:6.2f} ms ({row['fps']:5.1f} FPS) | "
                f"VRAM {row['vram_after_mb']:5.1f} MB (+{row['vram_delta_mb']:.1f} MB){acc_str}"
            )
        except Exception as exc:
            print(f"  [WARN] Failed: {exc}")
            rows.append({"model_dir": model_dir.name, "variant": fname, "requested_gpu": use_gpu, "error": str(exc)})

    out_path = ROOT / "benchmarks" / "w2_vision_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"hardware": get_hardware_snapshot(), "results": rows}, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
