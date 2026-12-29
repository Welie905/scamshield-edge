"""ScamShield Edge — Unified Multimodal FastAPI Backend (W3: Vision + Audio + Traditional Chinese OCR)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from backend.audio_engine import AudioDeepfakeEngine
from backend.deepfake_engine import DualDeepfakeEngine
from backend.gpu_monitor import get_hardware_snapshot
from backend.ocr_engine import OfflineOcrEngine

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_REPORT_PATH = ROOT / "benchmarks" / "w2_vision_benchmark.json"

app = FastAPI(
    title="ScamShield Edge API",
    version="0.3.0",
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
audio_engine = AudioDeepfakeEngine(
    onnx_filename="model_fp16.onnx",
    prefer_gpu=True,
)
ocr_engine = OfflineOcrEngine()


class TextAnalyzeRequest(BaseModel):
    text: str


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": "0.3.0",
        "models": {
            "vision": vision_engine.metadata(),
            "audio": audio_engine.metadata(),
            "ocr": {"name": "RapidOCR (PaddleOCR-v4 ONNX)", "offline": True},
        },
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


@app.post("/api/analyze/screenshot")
async def analyze_screenshot(
    file: UploadFile = File(...),
    include_vision: bool = Query(default=True),
    include_overlay: bool = Query(default=False),
) -> dict:
    raw = await file.read()
    image = Image.open(io.BytesIO(raw))
    ocr_result = ocr_engine.analyze_screenshot(image)
    vision_result = (
        vision_engine.analyze_image(image, include_overlay=include_overlay)
        if include_vision
        else None
    )
    return {
        "filename": file.filename,
        "image_size": {"width": image.width, "height": image.height},
        "ocr_analysis": ocr_result,
        "vision_analysis": vision_result,
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/analyze/audio")
async def analyze_audio(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    analysis = audio_engine.analyze_audio_bytes(raw)
    return {
        "filename": file.filename,
        "audio_analysis": analysis,
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/analyze/text")
def analyze_text(payload: TextAnalyzeRequest) -> dict:
    return {
        "scam_analysis": ocr_engine.analyze_text_indicators(payload.text),
    }


@app.get("/api/benchmark/vision")
def get_vision_benchmark() -> dict:
    if BENCHMARK_REPORT_PATH.exists():
        with open(BENCHMARK_REPORT_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"status": "not_run", "hint": "Run scripts/benchmark_w2_vision.py to generate metrics."}
