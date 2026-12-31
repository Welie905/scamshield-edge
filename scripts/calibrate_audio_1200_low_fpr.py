"""Strict 5-Fold Out-Of-Fold Low-FPR Audio Calibration on 1,200 Real/Modern-AI Clips (`audio1200`).

Addresses `scamshield_review.md` Issue #3 & #5:
1. Evaluates balanced chunk fusion (`0.50 * mean + 0.50 * max`) across 1,200 real audio clips
   (600 YouTube human + 600 Modern ElevenLabs/Polly/Kokoro/Hume AI).
2. Uses strict 5-Fold Stratified Out-Of-Fold calibration to shift the `0.50` decision threshold to
   an anti-scam Low-FPR operating point (`train FPR <= 9.5%`, targeting `OOF FPR <= 10%`) so real
   family voice messages are not falsely flagged 43% of the time.
3. Writes 100% synchronized, traceable calibration & OOF benchmark JSONs (`audio_calibration_oof.json`
   and `stress_audio_1200.json`) so code constants, benchmark tables, and README match identically.
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import psutil
import soundfile as sf
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.audio_engine import AudioDeepfakeEngine
from backend.gpu_monitor import get_hardware_snapshot


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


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


def fit_low_fpr_platt(x_train: np.ndarray, y_train: np.ndarray, target_fpr: float = 0.09) -> tuple[float, float]:
    """Fit Platt slope via logistic loss, then anchor intercept so `prob = 0.50` achieves `FPR <= target_fpr`."""
    def loss(params: np.ndarray) -> float:
        a, b = params
        p = np.clip(sigmoid(a * x_train + b), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(y_train * np.log(p) + (1.0 - y_train) * np.log(1.0 - p))) + 1e-4 * (a * a + b * b)

    res = minimize(loss, np.array([1.2, -3.0]), method="BFGS")
    slope = max(0.25, float(res.x[0]))
    neg_scores = x_train[y_train == 0]
    # Operating boundary d_thr where fraction of real voices > d_thr is <= target_fpr
    d_thr = float(np.quantile(neg_scores, 1.0 - target_fpr))
    # Set a * d_thr + b = 0 -> sigmoid(0) = 0.50
    intercept = -slope * d_thr
    return slope, intercept


def verify_m4a_and_long_timeline(engine: AudioDeepfakeEngine) -> None:
    """Verify .m4a (AAC) decoding via ffmpeg + 45s uniform timeline sampling."""
    sr = 16000
    t = np.linspace(0.0, 45.0, sr * 45, endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        wav_p = Path(td) / "src.wav"
        m4a_p = Path(td) / "line_voice.m4a"
        sf.write(str(wav_p), sig, sr)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(wav_p), "-c:a", "aac", "-b:a", "64k", str(m4a_p)],
            capture_output=True,
            timeout=25,
        )
        assert proc.returncode == 0 and m4a_p.exists(), "Failed to synthesize test .m4a"
        res = engine.analyze_audio_bytes(m4a_p.read_bytes(), max_chunks=4, chunk_sec=5.0)
        assert res["decoder"] == "ffmpeg_aac_m4a", res
        assert res["sampling_mode"] == "uniform_timeline_sample", res
        assert res["chunks_analyzed"] == 4 and res["chunk_results"][-1]["end_sec"] >= 43.0, res
        print(f"  [OK] .m4a AAC + 45s uniform timeline verified: decoder={res['decoder']}, chunks={[(c['start_sec'], c['end_sec']) for c in res['chunk_results']]}")


def main() -> None:
    vm = psutil.virtual_memory()
    print(f"System RAM free before calibration: {vm.available / (1024**3):.2f} GB / {vm.total / (1024**3):.2f} GB", flush=True)

    aud_dir = ROOT / "tests" / "samples" / "audio1200"
    files = sorted([p for p in aud_dir.iterdir() if p.is_file()])
    print(f"=== 5-Fold OOF Low-FPR Audio Calibration on {len(files)} Real/Modern-AI Clips ===", flush=True)

    engine = AudioDeepfakeEngine(onnx_filename="model_fp16.onnx", prefer_gpu=True)
    verify_m4a_and_long_timeline(engine)

    y_list: list[int] = []
    d_list: list[float] = []
    latencies: list[float] = []
    errs = 0

    for idx, p in enumerate(files, 1):
        truth = 1 if p.name.startswith("fake_") else 0
        try:
            r = engine.analyze_audio_bytes(p.read_bytes(), max_chunks=4, chunk_sec=5.0)
            y_list.append(truth)
            d_list.append(float(r["fused_logit_diff"]))
            latencies.append(float(r["total_latency_ms"]))
        except Exception:
            errs += 1
        if idx % 300 == 0 or idx == len(files):
            print(f"  [{idx}/{len(files)}] decoded={len(y_list)} errs={errs} avg={np.mean(latencies):.1f} ms", flush=True)

    y = np.array(y_list, dtype=np.float64)
    d = np.array(d_list, dtype=np.float64)

    # Strict 5-Fold Stratified Out-Of-Fold evaluation (target FPR <= 10%)
    rng = np.random.default_rng(2027)
    fi = rng.permutation(np.where(y == 1)[0])
    ri = rng.permutation(np.where(y == 0)[0])
    oof_p = np.zeros(len(y), dtype=np.float64)

    for fold in range(5):
        vi = np.concatenate([fi[fold::5], ri[fold::5]])
        tm = np.ones(len(y), dtype=bool)
        tm[vi] = False
        a_f, b_f = fit_low_fpr_platt(d[tm], y[tm], target_fpr=0.09)
        oof_p[vi] = sigmoid(a_f * d[vi] + b_f)

    m_oof = calc_metrics(y.astype(int), oof_p, thr=0.50)
    a_all, b_all = fit_low_fpr_platt(d, y, target_fpr=0.09)
    slope_r = round(a_all, 4)
    inter_r = round(b_all, 4)
    m_direct = calc_metrics(y.astype(int), sigmoid(slope_r * d + inter_r), thr=0.50)

    print(
        f"  [5-Fold OOF N={len(y)}] Acc={m_oof['accuracy_pct']}% (±{m_oof['ci95_pct']}%) | "
        f"AUC={m_oof['roc_auc']} | Prec={m_oof['precision_pct']}% | Rec={m_oof['recall_pct']}% | "
        f"FPR={m_oof['fpr_pct']}% | F1={m_oof['f1_pct']}%",
        flush=True,
    )
    print(f"  Exact Final Platt Constants -> AUDIO_PLATT_SLOPE = {slope_r}, AUDIO_PLATT_INTERCEPT = {inter_r}", flush=True)
    print(f"  [Direct @ ({slope_r}, {inter_r})] Acc={m_direct['accuracy_pct']}% | Rec={m_direct['recall_pct']}% | FPR={m_direct['fpr_pct']}%", flush=True)

    hw = get_hardware_snapshot(force_refresh=True)
    del engine
    gc.collect()

    cal_doc = {
        "dataset": "garystafford/deepfake-audio-detection (1,200 clips: 600 YouTube human + 600 ElevenLabs/Polly/Kokoro/Hume AI)",
        "n_clips": len(y_list),
        "cv_folds": 5,
        "calibration_policy": "Strict 5-Fold Stratified OOF Low-FPR Anti-Scam Operating Point (target FPR <= 10%)",
        "oof_metrics": m_oof,
        "platt_calibration": {
            "logit_diff_formula": "0.50 * mean(logit[0]-logit[1]) + 0.50 * max(logit[0]-logit[1])",
            "slope": slope_r,
            "intercept": inter_r,
        },
    }
    (ROOT / "benchmarks" / "audio_calibration_oof.json").write_text(
        json.dumps(cal_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stress_doc = {
        "dataset": "garystafford/deepfake-audio-detection (1,200 real clips: 600 YouTube human + 600 Modern AI)",
        "eval_protocol": "Strict 5-Fold Stratified Out-Of-Fold Low-FPR Calibration (Zero Data Leakage)",
        "decoded_clips": len(y_list),
        "decode_errors": errs,
        "ci95_pct": m_oof["ci95_pct"],
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "platt_slope": slope_r,
        "platt_intercept": inter_r,
        "direct_metrics": m_oof,
        "hardware": hw,
    }
    (ROOT / "benchmarks" / "stress_audio_1200.json").write_text(
        json.dumps(stress_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved synchronized benchmarks -> audio_calibration_oof.json & stress_audio_1200.json", flush=True)


if __name__ == "__main__":
    main()
