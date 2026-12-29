"""ScamShield Edge — FastAPI backend (W1 GPU inference & telemetry prototype)."""

from __future__ import annotations

import io
import time

import numpy as np
from fastapi import FastAPI, File, UploadFile
from PIL import Image

from backend.edge_engine import EdgeVisionEngine
from backend.gpu_monitor import get_hardware_snapshot

app = FastAPI(
    title="ScamShield Edge API",
    version="0.1.0",
    description="Offline lightweight multimodal anti-scam & Deepfake Edge AI engine (RTX 3050 4GB target).",
)

gpu_engine = EdgeVisionEngine(prefer_gpu=True)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "active_provider": gpu_engine.active_providers[0],
        "providers": gpu_engine.active_providers,
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    image = Image.open(io.BytesIO(raw))
    result = gpu_engine.predict_image(image)
    return {
        "filename": file.filename,
        "result": result,
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/benchmark")
def benchmark(iterations: int = 30) -> dict:
    iterations = max(5, min(iterations, 200))
    sample = np.random.default_rng(0).random((1, 3, 224, 224), dtype=np.float32)

    latencies = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        gpu_engine.session.run(None, {gpu_engine.input_name: sample})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "iterations": iterations,
        "provider": gpu_engine.active_providers[0],
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "fps_equivalent": round(1000.0 / float(np.mean(latencies)), 1),
        "hardware": get_hardware_snapshot(),
    }
