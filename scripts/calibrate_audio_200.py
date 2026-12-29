"""Out-of-fold 5-Fold Cross-Validated Platt Calibration for Wav2Vec2 FP16 Audio Deepfake Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.audio_engine import AudioDeepfakeEngine


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_platt(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit logistic regression P(fake | x) = sigmoid(a * x + b) via L2-regularized NLL."""
    def loss(params: np.ndarray) -> float:
        a, b = params
        p = np.clip(sigmoid(a * x + b), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        return float(nll + 1e-3 * (a * a + b * b))

    res = minimize(loss, np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return round(float(np.mean(cmp)), 4)


def main() -> None:
    aud_dir = ROOT / "tests" / "samples" / "audio200"
    manifest = json.loads((aud_dir / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"]

    engine = AudioDeepfakeEngine(onnx_filename="model_fp16.onnx", prefer_gpu=True)
    raw_diffs: list[float] = []
    labels: list[int] = []
    latencies: list[float] = []

    for it in items:
        p = aud_dir / it["file"]
        waveform, _, _ = engine._load_and_resample(p.read_bytes())
        min_len = engine.target_sr
        chunk_len = int(engine.target_sr * 5.0)
        if len(waveform) < min_len:
            waveform = np.pad(waveform, (0, min_len - len(waveform)))

        # Evaluate up to 2 chunks and take max(logit[0] - logit[1])
        chunk_diffs = []
        for start in range(0, min(len(waveform), chunk_len * 2), chunk_len):
            seg = waveform[start : start + chunk_len]
            if len(seg) < min_len:
                if chunk_diffs:
                    break
                seg = np.pad(seg, (0, min_len - len(seg)))
            inp = engine._normalize_chunk(seg)
            logits = np.asarray(engine.session.run(None, {engine.input_name: inp})[0], dtype=np.float32).reshape(-1)
            chunk_diffs.append(float(logits[0] - logits[1]))

        # Use mean+max blend consistent with engine
        score_raw = 0.65 * max(chunk_diffs) + 0.35 * float(np.mean(chunk_diffs))
        raw_diffs.append(score_raw)
        labels.append(1 if it["is_fake"] else 0)

    x = np.array(raw_diffs, dtype=np.float64)
    y = np.array(labels, dtype=np.float64)

    print(f"Raw logit[0]-logit[1] -> FAKE mean={x[y==1].mean():.4f} (std={x[y==1].std():.4f}) | REAL mean={x[y==0].mean():.4f} (std={x[y==0].std():.4f})")

    # Strict 5-fold stratified cross-validation (zero leakage!)
    rng = np.random.default_rng(42)
    fake_idx = rng.permutation(np.where(y == 1)[0])
    real_idx = rng.permutation(np.where(y == 0)[0])
    oof_probs = np.zeros_like(y)

    for fold in range(5):
        val_f = fake_idx[fold::5]
        val_r = real_idx[fold::5]
        val_i = np.concatenate([val_f, val_r])
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_i] = False
        a_f, b_f = fit_platt(x[tr_mask], y[tr_mask])
        oof_probs[val_i] = sigmoid(a_f * x[val_i] + b_f)

    # Fit final production parameters on full 200 clips
    a_full, b_full = fit_platt(x, y)

    pred = (oof_probs >= 0.50).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    acc = (tp + tn) / len(y) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    auc = compute_roc_auc(y, oof_probs)

    print(f"\n=== 5-Fold Out-Of-Fold Calibrated Audio Metrics (N={len(y)}) ===")
    print(f"Accuracy={acc:.2f}% | AUC={auc} | Precision={prec:.2f}% | Recall={rec:.2f}% | FPR={fpr:.2f}% | F1={f1:.2f}%")
    print(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"Fitted Platt params: slope={a_full:.4f}, intercept={b_full:.4f}")

    out_path = ROOT / "benchmarks" / "audio_calibration_oof.json"
    out_path.write_text(
        json.dumps(
            {
                "dataset": manifest["dataset"],
                "n_clips": len(y),
                "cv_folds": 5,
                "oof_metrics": {
                    "accuracy_pct": round(acc, 2),
                    "precision_pct": round(prec, 2),
                    "recall_pct": round(rec, 2),
                    "fpr_pct": round(fpr, 2),
                    "f1_pct": round(f1, 2),
                    "roc_auc": auc,
                    "tp": tp,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                },
                "platt_calibration": {
                    "logit_diff_formula": "logit[0] - logit[1]",
                    "slope": round(a_full, 6),
                    "intercept": round(b_full, 6),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
