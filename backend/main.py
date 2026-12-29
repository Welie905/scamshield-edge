"""ScamShield Edge — Unified Multimodal + Agentic AI FastAPI Backend (W4)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from backend.agent_orchestrator import ScamVerificationAgent
from backend.audio_engine import AudioDeepfakeEngine
from backend.deepfake_engine import DualDeepfakeEngine
from backend.gpu_monitor import get_hardware_snapshot
from backend.ocr_engine import OfflineOcrEngine

ROOT = Path(__file__).resolve().parent.parent
W2_BENCH_PATH = ROOT / "benchmarks" / "w2_vision_benchmark.json"
W3_BENCH_PATH = ROOT / "benchmarks" / "w3_multimodal_benchmark.json"
W4_BENCH_PATH = ROOT / "benchmarks" / "w4_agent_benchmark.json"

app = FastAPI(
    title="ScamShield Edge API",
    version="0.4.0",
    description="Offline lightweight multimodal anti-scam & Agentic AI verification engine (RTX 3050 4GB target).",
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
verification_agent = ScamVerificationAgent(
    vision_engine=vision_engine,
    audio_engine=audio_engine,
    ocr_engine=ocr_engine,
)


class TextAnalyzeRequest(BaseModel):
    text: str


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": "0.4.0",
        "agentic_ai": {
            "enabled": True,
            "mode": "offline_edge_autonomous_orchestrator",
            "tools": [
                "vision_deepfake_detector",
                "screenshot_ocr_extractor",
                "audio_deepfake_detector",
                "text_scam_analyzer",
                "domain_url_inspector",
                "cross_model_consistency_guard",
                "tw165_playbook_matcher",
            ],
        },
        "models": {
            "vision": vision_engine.metadata(),
            "audio": audio_engine.metadata(),
            "ocr": {"name": "RapidOCR (PaddleOCR-v4 ONNX)", "offline": True},
        },
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/agent/investigate")
async def agent_investigate(
    image: Optional[UploadFile] = File(default=None),
    audio: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    include_overlay: bool = Form(default=True),
) -> dict:
    """Unified Agentic AI investigation endpoint accepting any combination of image, audio, and text."""
    pil_image = None
    if image is not None:
        raw_img = await image.read()
        if raw_img:
            pil_image = Image.open(io.BytesIO(raw_img))

    audio_bytes = None
    if audio is not None:
        raw_aud = await audio.read()
        if raw_aud:
            audio_bytes = raw_aud

    cleaned_text = text.strip() if text and text.strip() else None

    if pil_image is None and audio_bytes is None and cleaned_text is None:
        raise HTTPException(
            status_code=400,
            detail="Please supply at least one input: image, audio, or text.",
        )

    result = verification_agent.investigate(
        image=pil_image,
        audio_bytes=audio_bytes,
        raw_text=cleaned_text,
        include_overlay=include_overlay,
    )
    return {
        "investigation": result,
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


@app.get("/api/benchmarks")
def get_all_benchmarks() -> dict:
    def _load(p: Path) -> dict | None:
        if p.exists():
            with open(p, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return None

    return {
        "w2_vision": _load(W2_BENCH_PATH),
        "w3_multimodal": _load(W3_BENCH_PATH),
        "w4_agent": _load(W4_BENCH_PATH),
    }
