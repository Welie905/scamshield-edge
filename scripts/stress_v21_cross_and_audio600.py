"""Run 600-Clip Modern AI Voice Stress Test + Diagnose Cross-Dataset Vision Generalization on FF++600."""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.audio_engine import AudioDeepfakeEngine
from backend.deepfake_engine import MODELS_DIR, OnnxForensicClassifier
from backend.gpu_monitor import get_hardware_snapshot


def wilson_ci95_halfwidth_pct(k: int, n: int) -> float:
    if n <= 0:
        return 0.0
    z = 1.959964
    p = k / n
    denom = 1.0 + (z * z) / n
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(half * 100.0, 2)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return round(float(np.mean(cmp)), 4)


def calc_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict:
    pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    n = len(y_true)
    acc = (tp + tn) / n * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "total": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy_pct": round(acc, 2),
        "ci95_pct": wilson_ci95_halfwidth_pct(tp + tn, n),
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "fpr_pct": round(fpr, 2),
        "f1_pct": round(f1, 2),
        "roc_auc": roc_auc(y_true, probs),
    }


def run_audio_600() -> None:
    aud_dir = ROOT / "tests" / "samples" / "audio600"
    files = sorted([p for p in aud_dir.iterdir() if p.is_file()])
    print(f"=== Expanded Audio Benchmark: 600 Real YouTube vs Modern AI Voice Clips (N={len(files)}) ===", flush=True)

    engine = AudioDeepfakeEngine(onnx_filename="model_fp16.onnx", prefer_gpu=True)
    y_list = []
    p_list = []
    latencies = []
    errors = 0

    for idx, p in enumerate(files, 1):
        truth = 1 if p.name.startswith("fake_") else 0
        try:
            res = engine.analyze_audio_bytes(p.read_bytes(), max_chunks=2, chunk_sec=5.0)
            y_list.append(truth)
            p_list.append(float(res["overall_fake_prob"]))
            latencies.append(float(res.get("total_latency_ms", res.get("inference_ms", 0.0))))
        except Exception as exc:
            errors += 1
            if errors <= 3:
                print(f"  [err] {p.name}: {exc}", flush=True)
        if idx % 200 == 0:
            print(f"  [{idx}/{len(files)}] decoded={len(y_list)}, errors={errors}, avg={np.mean(latencies):.1f} ms", flush=True)

    y_arr = np.array(y_list, dtype=int)
    p_arr = np.array(p_list, dtype=np.float64)
    m = calc_metrics(y_arr, p_arr, 0.50)
    print(
        f"  [Audio 600] Acc={m['accuracy_pct']}% (±{m['ci95_pct']}%) | AUC={m['roc_auc']} | "
        f"Prec={m['precision_pct']}% | Rec={m['recall_pct']}% | FPR={m['fpr_pct']}% | Errors={errors}",
        flush=True,
    )

    report = {
        "dataset": "garystafford/deepfake-audio-detection (600 real clips: 300 YouTube human + 300 ElevenLabs/Polly/Kokoro/Hume AI)",
        "decoded_clips": len(y_list),
        "decode_errors": errors,
        "ci95_pct": m["ci95_pct"],
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "direct_metrics": m,
        "hardware": get_hardware_snapshot(),
    }
    del engine
    gc.collect()

    out_path = ROOT / "benchmarks" / "stress_audio_600.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}\n", flush=True)


def diagnose_ffpp_backbones() -> None:
    ffpp_dir = ROOT / "tests" / "samples" / "ffpp600"
    files = sorted(ffpp_dir.glob("*.jpg"))
    y = np.array([1 if p.name.startswith("fake_") else 0 for p in files], dtype=int)
    print(f"=== Diagnosing Backbones on FF++600 (N={len(files)}) ===", flush=True)

    # Check both backbones directly on raw image vs resized-256 (resolution-matched!)
    for tag, mdir, fake_idx in [("DeepFake-v2", "deepfake_v2", 0), ("CommunityForensics-CVPR25", "community_forensics", None)]:
        clf = OnnxForensicClassifier(MODELS_DIR / mdir, "model_fp16.onnx", prefer_gpu=True, fake_index_override=fake_idx)
        raw_probs = []
        norm_probs = []
        for p in files:
            im = Image.open(p).convert("RGB")
            raw_probs.append(clf.predict(im)["fake_prob"])
            norm_probs.append(clf.predict(im.resize((256, 256), Image.Resampling.BILINEAR))["fake_prob"])
        del clf
        gc.collect()
        m_raw = calc_metrics(y, np.array(raw_probs))
        m_nrm = calc_metrics(y, np.array(norm_probs))
        print(f"  {tag:26s} RAW : Acc={m_raw['accuracy_pct']}% | AUC={m_raw['roc_auc']} | invAUC={round(1-m_raw['roc_auc'],4)} | FPR={m_raw['fpr_pct']}%", flush=True)
        print(f"  {tag:26s} 256 : Acc={m_nrm['accuracy_pct']}% | AUC={m_nrm['roc_auc']} | invAUC={round(1-m_nrm['roc_auc'],4)} | FPR={m_nrm['fpr_pct']}%", flush=True)


if __name__ == "__main__":
    run_audio_600()
    diagnose_ffpp_backbones()
