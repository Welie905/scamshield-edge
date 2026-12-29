"""W1 Verification Script: Benchmark RTX 3050 DirectML GPU vs CPU ONNX inference."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.edge_engine import EdgeVisionEngine
from backend.gpu_monitor import get_hardware_snapshot


def run_bench(engine: EdgeVisionEngine, runs: int = 40) -> tuple[float, float]:
    sample = np.random.default_rng(7).random((1, 3, 224, 224), dtype=np.float32)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        engine.session.run(None, {engine.input_name: sample})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.percentile(times, 95))


def main() -> None:
    print("=== ScamShield Edge — W1 RTX 3050 Benchmark ===")
    before = get_hardware_snapshot()
    print(f"GPU: {before['gpu_name']} | VRAM Before: {before['vram_used_mb']} / {before['vram_total_mb']} MB")

    cpu_engine = EdgeVisionEngine(prefer_gpu=False)
    cpu_avg, cpu_p95 = run_bench(cpu_engine)
    print(f"[CPU] {cpu_engine.active_providers[0]} -> avg {cpu_avg:.2f} ms | p95 {cpu_p95:.2f} ms")

    gpu_engine = EdgeVisionEngine(prefer_gpu=True)
    gpu_avg, gpu_p95 = run_bench(gpu_engine)
    after = get_hardware_snapshot()
    print(f"[GPU] {gpu_engine.active_providers[0]} -> avg {gpu_avg:.2f} ms | p95 {gpu_p95:.2f} ms")
    print(f"VRAM After: {after['vram_used_mb']} / {after['vram_total_mb']} MB ({after['vram_percent']}%)")
    print(f"RAM Used: {after['ram_used_gb']} / {after['ram_total_gb']} GB ({after['ram_percent']}%)")
    if gpu_avg > 0:
        print(f"Speedup (CPU / GPU): {cpu_avg / gpu_avg:.2f}x")


if __name__ == "__main__":
    main()
