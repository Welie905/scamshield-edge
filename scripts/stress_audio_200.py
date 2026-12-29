"""Battlefield B: Real Human vs Real AI Voice Deepfake Audit (200 Public Audio Clips)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.audio_engine import AudioDeepfakeEngine
from backend.gpu_monitor import get_hardware_snapshot


def compute_roc_auc(y_true: list[int], y_scores: list[float]) -> float:
    pos = np.array([s for t, s in zip(y_true, y_scores) if t == 1], dtype=np.float64)
    neg = np.array([s for t, s in zip(y_true, y_scores) if t == 0], dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return round(float(np.mean(cmp)), 4)


def metrics_for(y_true: list[int], y_scores: list[float], threshold: float = 0.50) -> dict:
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    total = max(1, len(y_true))
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "total": len(y_true),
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
        "roc_auc": compute_roc_auc(y_true, y_scores),
    }


def main() -> None:
    aud_dir = ROOT / "tests" / "samples" / "audio200"
    manifest_path = aud_dir / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}. Run fetch_stress_datasets.py first."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    print(f"=== Battlefield B: Audio Deepfake Audit on {len(items)} clips ({manifest['dataset']}) ===")

    engine = AudioDeepfakeEngine(onnx_filename="model_fp16.onnx", prefer_gpu=True)
    y_true: list[int] = []
    y_scores: list[float] = []
    latencies: list[float] = []
    errors = 0

    for idx, it in enumerate(items, 1):
        p = aud_dir / it["file"]
        if not p.exists():
            continue
        try:
            res = engine.analyze_audio_bytes(p.read_bytes(), max_chunks=2, chunk_sec=5.0)
            y_true.append(1 if it["is_fake"] else 0)
            y_scores.append(res["overall_fake_prob"])
            latencies.append(res["total_latency_ms"])
        except Exception as exc:
            errors += 1
            if errors <= 5:
                print(f"  [WARN] decode error {it['file']}: {exc}")

        if idx % 50 == 0 or idx == len(items):
            print(f"  [{idx:3d}/{len(items)}] decoded={len(y_true)} errors={errors}", flush=True)

    fake_scores = [s for t, s in zip(y_true, y_scores) if t == 1]
    real_scores = [s for t, s in zip(y_true, y_scores) if t == 0]
    m_direct = metrics_for(y_true, y_scores, 0.50)
    m_inverted = metrics_for(y_true, [1.0 - s for s in y_scores], 0.50)

    print(f"\nMean Score -> FAKE: {np.mean(fake_scores):.4f} vs REAL: {np.mean(real_scores):.4f}")
    print(
        f"[Direct  ] Acc={m_direct['accuracy_pct']}% | AUC={m_direct['roc_auc']} | "
        f"Prec={m_direct['precision_pct']}% | Rec={m_direct['recall_pct']}% | FPR={m_direct['fpr_pct']}% | F1={m_direct['f1_pct']}%"
    )
    print(
        f"[Inverted] Acc={m_inverted['accuracy_pct']}% | AUC={m_inverted['roc_auc']} | "
        f"Prec={m_inverted['precision_pct']}% | Rec={m_inverted['recall_pct']}% | FPR={m_inverted['fpr_pct']}% | F1={m_inverted['f1_pct']}%"
    )
    print(f"Avg Latency: {np.mean(latencies):.2f} ms | P95: {np.percentile(latencies, 95):.2f} ms | Errors: {errors}")

    out_path = ROOT / "benchmarks" / "stress_audio_200.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": manifest["dataset"],
                "hardware": get_hardware_snapshot(),
                "decoded_clips": len(y_true),
                "decode_errors": errors,
                "mean_fake_score": round(float(np.mean(fake_scores)), 4),
                "mean_real_score": round(float(np.mean(real_scores)), 4),
                "direct_metrics": m_direct,
                "inverted_metrics": m_inverted,
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
