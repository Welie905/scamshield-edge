"""W6 Formal Quantitative Evaluation: 100 Labeled Faces (50 Fake + 50 Real) on RTX 3050 4GB."""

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

from backend.deepfake_engine import MODELS_DIR, DualDeepfakeEngine, OnnxForensicClassifier
from backend.gpu_monitor import get_hardware_snapshot


def load_val100() -> list[tuple[Path, int]]:
    val_dir = ROOT / "tests" / "samples" / "val100"
    samples: list[tuple[Path, int]] = []
    for p in sorted(val_dir.glob("*.jpg")):
        is_fake = 1 if "_lbl0" in p.name else 0
        samples.append((p, is_fake))
    return samples


def compute_metrics(y_true: list[int], y_pred: list[int], latencies: list[float]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    total = len(y_true)
    acc = (tp + tn) / max(1, total)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy_pct": round(acc * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / float(np.mean(latencies)), 1),
    }


def eval_single_classifier(variant: str, samples: list[tuple[Path, int]]) -> dict:
    hw_before = get_hardware_snapshot()
    clf = OnnxForensicClassifier(
        MODELS_DIR / "deepfake_v2",
        variant,
        prefer_gpu=True,
        fake_index_override=0,
    )
    y_true, y_pred, latencies = [], [], []
    for p, is_fake in samples:
        res = clf.predict(Image.open(p))
        y_true.append(is_fake)
        y_pred.append(1 if res["fake_prob"] >= 0.50 else 0)
        latencies.append(res["latency_ms"])

    hw_after = get_hardware_snapshot()
    metrics = compute_metrics(y_true, y_pred, latencies)
    metrics["model"] = f"DeepFakeDetector-v2 ({variant})"
    metrics["size_mb"] = clf.file_size_mb
    metrics["provider"] = clf.active_provider
    metrics["vram_after_mb"] = hw_after["vram_used_mb"]
    metrics["vram_delta_mb"] = round(max(0.0, hw_after["vram_used_mb"] - hw_before["vram_used_mb"]), 1)

    del clf
    gc.collect()
    return metrics


def eval_e2e_pipeline(samples: list[tuple[Path, int]]) -> dict:
    engine = DualDeepfakeEngine(face_variant="model_fp16.onnx", scene_variant="model_fp16.onnx", prefer_gpu=True)
    y_true, y_pred, latencies = [], [], []
    faces_found = 0
    for p, is_fake in samples:
        res = engine.analyze_image(Image.open(p), include_overlay=False)
        y_true.append(is_fake)
        y_pred.append(1 if res["overall_fake_prob"] >= 0.50 else 0)
        latencies.append(res["total_latency_ms"])
        if res["faces_detected"] > 0:
            faces_found += 1

    hw_after = get_hardware_snapshot()
    metrics = compute_metrics(y_true, y_pred, latencies)
    metrics["pipeline"] = "ScamShield DualDeepfakeEngine E2E (YuNet + FP16 DirectML)"
    metrics["face_detection_rate_pct"] = round(faces_found / max(1, len(samples)) * 100.0, 1)
    metrics["vram_after_mb"] = hw_after["vram_used_mb"]
    del engine
    gc.collect()
    return metrics


def main() -> None:
    samples = load_val100()
    n_fake = sum(x[1] for x in samples)
    n_real = len(samples) - n_fake
    print(f"=== W6 Formal 100-Sample Benchmark ({n_fake} Fake + {n_real} Real) ===")
    assert len(samples) == 100, f"Expected 100 samples, got {len(samples)}"

    fp16_m = eval_single_classifier("model_fp16.onnx", samples)
    print(
        f"[FP16] Acc={fp16_m['accuracy_pct']}% | Prec={fp16_m['precision_pct']}% | "
        f"Rec={fp16_m['recall_pct']}% | F1={fp16_m['f1_pct']}% | "
        f"{fp16_m['avg_latency_ms']} ms ({fp16_m['fps']} FPS) | VRAM +{fp16_m['vram_delta_mb']} MB"
    )

    int8_m = eval_single_classifier("model_int8.onnx", samples)
    print(
        f"[INT8] Acc={int8_m['accuracy_pct']}% | Prec={int8_m['precision_pct']}% | "
        f"Rec={int8_m['recall_pct']}% | F1={int8_m['f1_pct']}% | "
        f"{int8_m['avg_latency_ms']} ms ({int8_m['fps']} FPS) | VRAM +{int8_m['vram_delta_mb']} MB"
    )

    e2e_m = eval_e2e_pipeline(samples)
    print(
        f"[E2E ] Acc={e2e_m['accuracy_pct']}% | Prec={e2e_m['precision_pct']}% | "
        f"Rec={e2e_m['recall_pct']}% | F1={e2e_m['f1_pct']}% | "
        f"{e2e_m['avg_latency_ms']} ms | FaceDet={e2e_m['face_detection_rate_pct']}% | VRAM {e2e_m['vram_after_mb']} MB"
    )

    out_path = ROOT / "benchmarks" / "w6_full_eval_100.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "Hemg/deepfake-and-real-images (100 balanced samples: 50 Fake, 50 Real)",
        "hardware": get_hardware_snapshot(),
        "deepfake_v2_fp16": fp16_m,
        "deepfake_v2_int8": int8_m,
        "e2e_pipeline_fp16": e2e_m,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved W6 100-sample evaluation -> {out_path}")


if __name__ == "__main__":
    main()
