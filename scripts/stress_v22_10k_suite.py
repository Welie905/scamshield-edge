"""v2.2 Remaining 10,000+ Scale Benchmarks: 1,200 Audio Clips + 1,000 Vision Robustness (500 LINE q65 + 500 INT8)."""

from __future__ import annotations

import gc
import io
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
from backend.deepfake_engine import MODELS_DIR, DualDeepfakeEngine, OnnxForensicClassifier
from backend.gpu_monitor import get_hardware_snapshot


def wilson_ci95(k: int, n: int) -> float:
    z = 1.959964
    p = k / n
    denom = 1.0 + (z * z) / n
    return round((z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom * 100.0, 2)


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return round(float(np.mean(cmp)), 4)


def calc_metrics(y: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict:
    pred = (probs >= thr).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    n = len(y)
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
        "ci95_pct": wilson_ci95(tp + tn, n),
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "fpr_pct": round(fpr, 2),
        "f1_pct": round(f1, 2),
        "roc_auc": roc_auc(y, probs),
    }


def run_audio_1200() -> dict:
    d = ROOT / "tests" / "samples" / "audio1200"
    files = sorted([p for p in d.iterdir() if p.is_file()])
    print(f"=== Audio 1,200 Stress Test (N={len(files)}) ===", flush=True)
    eng = AudioDeepfakeEngine(onnx_filename="model_fp16.onnx", prefer_gpu=True)
    y_l, p_l, lats = [], [], []
    errs = 0
    for idx, p in enumerate(files, 1):
        truth = 1 if p.name.startswith("fake_") else 0
        try:
            r = eng.analyze_audio_bytes(p.read_bytes(), max_chunks=2, chunk_sec=5.0)
            y_l.append(truth)
            p_l.append(float(r["overall_fake_prob"]))
            lats.append(float(r["total_latency_ms"]))
        except Exception:
            errs += 1
        if idx % 300 == 0 or idx == len(files):
            print(f"  [audio1200] {idx}/{len(files)} decoded={len(y_l)} errs={errs} avg={np.mean(lats):.1f} ms", flush=True)
    m = calc_metrics(np.array(y_l, dtype=int), np.array(p_l, dtype=np.float64))
    print(f"  -> Audio 1,200: Acc={m['accuracy_pct']}% (±{m['ci95_pct']}%) | AUC={m['roc_auc']} | Rec={m['recall_pct']}% | Errs={errs}", flush=True)
    del eng
    gc.collect()
    rep = {
        "dataset": "garystafford/deepfake-audio-detection (1,200 real clips: 600 YouTube human + 600 Modern AI)",
        "decoded_clips": len(y_l),
        "decode_errors": errs,
        "ci95_pct": m["ci95_pct"],
        "avg_latency_ms": round(float(np.mean(lats)), 2),
        "direct_metrics": m,
    }
    (ROOT / "benchmarks" / "stress_audio_1200.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def run_robustness_1000() -> dict:
    d = ROOT / "tests" / "samples" / "eval_holdout_3000"
    fakes = sorted(d.glob("fake_*.jpg"))[:250]
    reals = sorted(d.glob("real_*.jpg"))[:250]
    files = fakes + reals
    y = np.array([1] * len(fakes) + [0] * len(reals), dtype=int)

    print(f"=== Vision Robustness 1,000 (500 LINE JPEG q=65 + 500 INT8) ===", flush=True)
    eng = DualDeepfakeEngine(prefer_gpu=True, enable_meta_fusion=True)
    p_line, l_line = [], []
    for p in files:
        im = Image.open(p).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=65)
        buf.seek(0)
        im_q65 = Image.open(buf).convert("RGB")
        t0 = time.perf_counter()
        r = eng.analyze_image(im_q65, include_overlay=False)
        l_line.append((time.perf_counter() - t0) * 1000.0)
        p_line.append(float(r["overall_fake_prob"]))
    m_line = calc_metrics(y, np.array(p_line, dtype=np.float64))
    del eng
    gc.collect()
    print(f"  -> LINE JPEG q=65 (500): Acc={m_line['accuracy_pct']}% (±{m_line['ci95_pct']}%) | AUC={m_line['roc_auc']}", flush=True)

    clf_i8 = OnnxForensicClassifier(MODELS_DIR / "deepfake_v2", "model_int8.onnx", prefer_gpu=True, fake_index_override=0)
    p_i8, l_i8 = [], []
    for p in files:
        r = clf_i8.predict(Image.open(p).convert("RGB"))
        p_i8.append(float(r["fake_prob"]))
        l_i8.append(float(r["latency_ms"]))
    m_i8 = calc_metrics(y, np.array(p_i8, dtype=np.float64))
    del clf_i8
    gc.collect()
    print(f"  -> INT8 Quantized (500): Acc={m_i8['accuracy_pct']}% (±{m_i8['ci95_pct']}%) | AUC={m_i8['roc_auc']}", flush=True)

    rep = {
        "line_jpeg_q65_500": {**m_line, "avg_latency_ms": round(float(np.mean(l_line)), 2)},
        "int8_500": {**m_i8, "avg_latency_ms": round(float(np.mean(l_i8)), 2)},
    }
    (ROOT / "benchmarks" / "stress_robustness_1000.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    run_audio_1200()
    run_robustness_1000()


if __name__ == "__main__":
    main()
