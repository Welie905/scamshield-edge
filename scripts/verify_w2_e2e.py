"""End-to-end W2 verification on 20 labeled Real vs Deepfake faces through FastAPI /api/analyze/vision."""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

from fastapi import UploadFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.main import analyze_vision, health


async def main() -> None:
    print("=== 1. FastAPI /api/health ===")
    h = health()
    print("Status:", h["status"], "| Version:", h["version"])
    print("Face Specialist:", h["models"]["face_specialist"])
    print("Scene Forensics:", h["models"]["scene_forensics"])
    print("Hardware:", h["hardware"])

    val_dir = ROOT / "tests" / "samples" / "val20"
    files = sorted(val_dir.glob("*.jpg"))
    assert len(files) >= 4, f"Expected val20 samples in {val_dir}"

    print(f"\n=== 2. FastAPI /api/analyze/vision E2E on {len(files)} Ground-Truth Samples ===")
    tp = tn = fp = fn = 0
    latencies = []
    for p in files:
        truth = "FAKE" if "_lbl0" in p.name else "REAL"
        upload = UploadFile(filename=p.name, file=io.BytesIO(p.read_bytes()))
        # Include forensic overlay on first 2 samples to verify PNG generation too
        res = await analyze_vision(file=upload, include_overlay=(p.name.endswith("_00_lbl0.jpg") or p.name.endswith("_00_lbl1.jpg")))
        va = res["vision_analysis"]
        latencies.append(va["total_latency_ms"])
        pred = "FAKE" if va["overall_fake_prob"] >= 0.50 else "REAL"

        if truth == "FAKE" and pred == "FAKE":
            tp += 1
        elif truth == "REAL" and pred == "REAL":
            tn += 1
        elif truth == "REAL" and pred == "FAKE":
            fp += 1
        else:
            fn += 1

        mark = "PASS" if pred == truth else "MISS"
        print(
            f"  [{mark}] {p.name:18s} truth={truth} pred={pred} "
            f"score={va['risk_score_100']:5.1f} [{va['risk_level']:8s}] "
            f"faces={va['faces_detected']} mode={va['resolution_mode']} {va['total_latency_ms']:5.1f}ms"
        )

    total = tp + tn + fp + fn
    acc = (tp + tn) / total * 100.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    avg_ms = sum(latencies) / len(latencies)
    print(
        f"\n=== W2 E2E Summary ===\n"
        f"Accuracy: {acc:.1f}% ({tp+tn}/{total}) | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}\n"
        f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}\n"
        f"Avg E2E Latency: {avg_ms:.2f} ms\n"
        f"Hardware after E2E: {health()['hardware']}"
    )


if __name__ == "__main__":
    asyncio.run(main())
