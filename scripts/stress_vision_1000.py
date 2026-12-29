"""Battlefield A: 1,000-Image Disjoint Vision Deepfake Stress Test + LINE Compression Robustness + VRAM Stability."""

from __future__ import annotations

import gc
import io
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


def compute_roc_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Pure-NumPy exact ROC-AUC (Mann-Whitney U statistic)."""
    pos = np.array([s for t, s in zip(y_true, y_scores) if t == 1], dtype=np.float64)
    neg = np.array([s for t, s in zip(y_true, y_scores) if t == 0], dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Broadcast comparison: (P, N)
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return round(float(np.mean(cmp)), 4)


def compute_metrics(y_true: list[int], y_scores: list[float], latencies: list[float], threshold: float = 0.50) -> dict:
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    total = len(y_true)
    acc = (tp + tn) / max(1, total)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    auc = compute_roc_auc(y_true, y_scores)
    return {
        "total": total,
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy_pct": round(acc * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "fpr_pct": round(fpr * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "roc_auc": auc,
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2),
        "fps": round(1000.0 / float(np.mean(latencies)), 1),
    }


def simulate_line_jpeg_compression(img: Image.Image, quality: int = 65) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    eval_dir = ROOT / "tests" / "samples" / "eval1000"
    files = sorted(eval_dir.glob("*.jpg"))
    samples = [(p, 1 if "_lbl0" in p.name else 0) for p in files]
    n_fake = sum(x[1] for x in samples)
    n_real = len(samples) - n_fake
    print(f"=== Battlefield A: 1,000-Sample Vision Stress Test ({n_fake} Fake + {n_real} Real) ===")
    assert len(samples) >= 950, f"Expected ~1000 samples, found {len(samples)}"

    # 1. Full 1,000-image End-to-End DualDeepfakeEngine stress test + VRAM stability sampling
    engine = DualDeepfakeEngine(face_variant="model_fp16.onnx", scene_variant="model_fp16.onnx", prefer_gpu=True)
    y_true: list[int] = []
    y_scores: list[float] = []
    latencies: list[float] = []
    vram_timeline: list[dict] = []
    faces_detected_count = 0

    t_all = time.perf_counter()
    for idx, (p, is_fake) in enumerate(samples, 1):
        img = Image.open(p)
        res = engine.analyze_image(img, include_overlay=False)
        y_true.append(is_fake)
        y_scores.append(res["overall_fake_prob"])
        latencies.append(res["total_latency_ms"])
        if res["faces_detected"] > 0:
            faces_detected_count += 1

        if idx % 200 == 0 or idx == 1 or idx == len(samples):
            hw = get_hardware_snapshot()
            vram_timeline.append({"step": idx, "vram_mb": hw["vram_used_mb"], "ram_gb": hw["ram_used_gb"]})
            print(f"  [{idx:4d}/{len(samples)}] VRAM={hw['vram_used_mb']:.0f} MB | RAM={hw['ram_used_gb']:.2f} GB", flush=True)

    wall_sec = round(time.perf_counter() - t_all, 2)
    e2e_1000 = compute_metrics(y_true, y_scores, latencies, threshold=0.50)
    e2e_1000["wall_time_sec"] = wall_sec
    e2e_1000["face_detection_rate_pct"] = round(faces_detected_count / len(samples) * 100.0, 2)
    vram_start = vram_timeline[0]["vram_mb"]
    vram_end = vram_timeline[-1]["vram_mb"]
    vram_max = max(v["vram_mb"] for v in vram_timeline)
    e2e_1000["vram_stability"] = {
        "start_mb": vram_start,
        "end_mb": vram_end,
        "max_mb": vram_max,
        "drift_mb": round(vram_end - vram_start, 1),
        "timeline": vram_timeline,
    }
    print(
        f"[E2E 1000] Acc={e2e_1000['accuracy_pct']}% | AUC={e2e_1000['roc_auc']} | "
        f"Prec={e2e_1000['precision_pct']}% | Rec={e2e_1000['recall_pct']}% | FPR={e2e_1000['fpr_pct']}% | "
        f"F1={e2e_1000['f1_pct']}% | avg={e2e_1000['avg_latency_ms']}ms p95={e2e_1000['p95_latency_ms']}ms | "
        f"VRAM drift={e2e_1000['vram_stability']['drift_mb']} MB"
    )

    # 2. LINE-style JPEG q=65 compression robustness test on 200 balanced samples (100 Fake + 100 Real)
    fake_sub = [x for x in samples if x[1] == 1][:100]
    real_sub = [x for x in samples if x[1] == 0][:100]
    sub200 = fake_sub + real_sub
    y_t_c, y_s_c, lat_c = [], [], []
    for p, is_fake in sub200:
        comp_img = simulate_line_jpeg_compression(Image.open(p), quality=65)
        res = engine.analyze_image(comp_img, include_overlay=False)
        y_t_c.append(is_fake)
        y_s_c.append(res["overall_fake_prob"])
        lat_c.append(res["total_latency_ms"])
    line_q65 = compute_metrics(y_t_c, y_s_c, lat_c, threshold=0.50)
    print(
        f"[LINE q65 (200)] Acc={line_q65['accuracy_pct']}% | AUC={line_q65['roc_auc']} | "
        f"Rec={line_q65['recall_pct']}% | FPR={line_q65['fpr_pct']}% | F1={line_q65['f1_pct']}%"
    )

    del engine
    gc.collect()

    # 3. Also evaluate INT8 lightweight variant on the 200 subset for direct 200-sample FP16 vs INT8 comparison
    int8_clf = OnnxForensicClassifier(MODELS_DIR / "deepfake_v2", "model_int8.onnx", prefer_gpu=True, fake_index_override=0)
    y_t_i, y_s_i, lat_i = [], [], []
    for p, is_fake in sub200:
        res = int8_clf.predict(Image.open(p))
        y_t_i.append(is_fake)
        y_s_i.append(res["fake_prob"])
        lat_i.append(res["latency_ms"])
    int8_200 = compute_metrics(y_t_i, y_s_i, lat_i, threshold=0.50)
    print(
        f"[INT8 (200)]     Acc={int8_200['accuracy_pct']}% | AUC={int8_200['roc_auc']} | "
        f"Rec={int8_200['recall_pct']}% | F1={int8_200['f1_pct']}% | avg={int8_200['avg_latency_ms']}ms"
    )

    out_path = ROOT / "benchmarks" / "stress_vision_1000.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": "Hemg/deepfake-and-real-images (1,000 disjoint samples: 500 Fake + 500 Real)",
                "hardware": get_hardware_snapshot(),
                "e2e_1000_fp16": e2e_1000,
                "line_jpeg_q65_200": line_q65,
                "int8_200": int8_200,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
