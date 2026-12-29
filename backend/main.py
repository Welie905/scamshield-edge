"""ScamShield Edge — FastAPI backend (W2 Real Open-Source Lightweight Deepfake Vision Engine)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from backend.deepfake_engine import DualDeepfakeEngine
from backend.gpu_monitor import get_hardware_snapshot

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_REPORT_PATH = ROOT / "benchmarks" / "w2_vision_benchmark.json"

app = FastAPI(
    title="ScamShield Edge API",
    version="0.2.0",
    description="Offline lightweight multimodal anti-scam & Deepfake Edge AI engine (RTX 3050 4GB target).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vision_engine = DualDeepfakeEngine(
    face_variant="model_fp16.onnx",
    scene_variant="model_fp16.onnx",
    prefer_gpu=True,
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": "0.2.0",
        "models": vision_engine.metadata(),
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/analyze/vision")
async def analyze_vision(
    file: UploadFile = File(...),
    include_overlay: bool = Query(default=True),
) -> dict:
    raw = await file.read()
    image = Image.open(io.BytesIO(raw))
    analysis = vision_engine.analyze_image(image, include_overlay=include_overlay)
    return {
        "filename": file.filename,
        "image_size": {"width": image.width, "height": image.height},
        "vision_analysis": analysis,
        "hardware": get_hardware_snapshot(),
    }


@app.get("/api/benchmark/vision")
def get_vision_benchmark() -> dict:
    if BENCHMARK_REPORT_PATH.exists():
        with open(BENCHMARK_REPORT_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"status": "not_run", "hint": "Run scripts/benchmark_w2_vision.py to generate metrics."}
