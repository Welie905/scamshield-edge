"""ScamShield Edge — Offline Lightweight Multimodal + Agentic AI FastAPI Backend (v2.3)."""

from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from pydantic import BaseModel

from backend.agent_orchestrator import ScamVerificationAgent
from backend.audio_engine import AudioDeepfakeEngine
from backend.audit_logger import (
    clear_audit_log,
    export_audit_csv,
    log_investigation_event,
    read_recent_events,
)
from backend.deepfake_engine import DualDeepfakeEngine
from backend.gpu_monitor import get_hardware_snapshot
from backend.hardware_profile import detect_hardware_profile, profile_to_dict
from backend.lan_qr import build_qr_png_b64, get_lan_ip
from backend.ocr_engine import OfflineOcrEngine
from backend.paths import APP_DIR, BENCH_DIR, BUNDLE_DIR, FRONTEND_DIR
from backend.video_engine import VideoForensicsEngine

ROOT = APP_DIR

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_AUDIO_BYTES = 30 * 1024 * 1024  # 30 MB
MAX_VIDEO_BYTES = 80 * 1024 * 1024  # 80 MB
MAX_TEXT_CHARS = 20_000

app = FastAPI(
    title="ScamShield Edge API",
    version="2.3.0",
    description="Offline lightweight multimodal anti-scam, Meta-Fusion ONNX & Agentic AI verification engine.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_INFERENCE_LOCK = threading.Lock()

hardware_profile = detect_hardware_profile(force_cpu=os.getenv("SCAMSHIELD_FORCE_CPU", "0") == "1")

vision_engine = DualDeepfakeEngine(
    face_variant=hardware_profile.vision_face_variant,
    scene_variant=hardware_profile.vision_scene_variant,
    prefer_gpu=hardware_profile.prefer_gpu,
)
audio_engine = AudioDeepfakeEngine(
    onnx_filename=hardware_profile.audio_variant,
    prefer_gpu=hardware_profile.prefer_gpu,
)
ocr_engine = OfflineOcrEngine()
video_engine = VideoForensicsEngine(vision_engine=vision_engine, audio_engine=audio_engine)
verification_agent = ScamVerificationAgent(
    vision_engine=vision_engine,
    audio_engine=audio_engine,
    ocr_engine=ocr_engine,
)


class TextAnalyzeRequest(BaseModel):
    text: str


class LiveSessionSummaryRequest(BaseModel):
    mode: str = "webcam"
    frames_scanned: int = 0
    avg_risk_100: float = 0.0
    peak_risk_100: float = 0.0
    alert_triggered: bool = False
    avg_latency_ms: float = 0.0


def _safe_open_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image file exceeds 20 MB safety limit.")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")


def _validate_audio_bytes(raw: bytes) -> bytes:
    if len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 30 MB safety limit.")
    if len(raw) < 64:
        raise HTTPException(status_code=400, detail="Audio file is empty or truncated.")
    return raw


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": "2.3.0",
        "hardware_profile": profile_to_dict(hardware_profile),
        "agentic_ai": {
            "enabled": True,
            "mode": "offline_edge_autonomous_orchestrator",
            "tools": [
                "vision_deepfake_detector_meta_fusion_v2",
                "video_av_temporal_flicker_detector",
                "live_webcam_screen_guard",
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
    pil_image = None
    if image is not None:
        raw_img = await image.read()
        if raw_img:
            pil_image = _safe_open_image(raw_img)

    audio_bytes = None
    if audio is not None:
        raw_aud = await audio.read()
        if raw_aud:
            audio_bytes = _validate_audio_bytes(raw_aud)

    cleaned_text = text.strip()[:MAX_TEXT_CHARS] if text and text.strip() else None

    if pil_image is None and audio_bytes is None and cleaned_text is None:
        raise HTTPException(status_code=400, detail="Please supply at least one input: image, audio, or text.")

    try:
        with _INFERENCE_LOCK:
            result = verification_agent.investigate(
                image=pil_image,
                audio_bytes=audio_bytes,
                raw_text=cleaned_text,
                include_overlay=include_overlay,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process uploaded media: {exc}")

    hw = get_hardware_snapshot()
    parts = []
    if image and image.filename:
        parts.append(f"圖:{image.filename}")
    if audio and audio.filename:
        parts.append(f"音:{audio.filename}")
    if cleaned_text:
        parts.append(f"文:{cleaned_text[:18]}...")
    log_investigation_event(
        source="api_investigate",
        input_label=" / ".join(parts) or "自訂輸入",
        verdict=result["verdict"],
        modality_scores=result["modality_scores"],
        latency_ms=result["total_agent_latency_ms"],
        vram_mb=hw["vram_used_mb"],
    )
    return {"investigation": result, "hardware": hw}


@app.post("/api/analyze/video")
async def analyze_video(
    file: UploadFile = File(...),
    max_frames: int = Query(default=10, ge=3, le=20),
) -> dict:
    """v2.0 Audio-Visual Dual-Track .mp4 Deepfake & Temporal Flicker Forensics."""
    raw = await file.read()
    if len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video file exceeds 80 MB safety limit.")
    if len(raw) < 256:
        raise HTTPException(status_code=400, detail="Video file is empty or invalid.")
    try:
        with _INFERENCE_LOCK:
            va = video_engine.analyze_video_bytes(raw, filename=file.filename or "upload.mp4", max_frames=max_frames)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Video analysis failed: {exc}")

    hw = get_hardware_snapshot()
    log_investigation_event(
        source="api_video",
        input_label=f"影:{file.filename or 'upload.mp4'}",
        verdict={
            "final_risk_score_100": va["overall_risk_score_100"],
            "risk_level": va["risk_level"],
            "attack_pattern_zh": "影音雙軌換臉／變聲鑑識",
            "playbook": {
                "playbook_id": "TW165_VIDEO_AV_FORENSICS",
                "name_zh": "AI 換臉視訊影音雙軌鑑識",
            },
        },
        modality_scores={
            "vision_risk_100": va["visual_risk_100"],
            "audio_risk_100": va["audio_risk_100"],
            "text_risk_100": None,
            "url_risk_100": None,
        },
        latency_ms=va["total_latency_ms"],
        vram_mb=hw["vram_used_mb"],
    )
    return {"video_analysis": va, "hardware": hw}


@app.post("/api/analyze/live-frame")
async def analyze_live_frame(file: UploadFile = File(...)) -> dict:
    """Ultra-fast real-time single-frame Deepfake detector for Live Webcam / Screen Guard."""
    img = _safe_open_image(await file.read())
    with _INFERENCE_LOCK:
        return vision_engine.analyze_live_frame(img)


@app.post("/api/audit/log-live-session")
def log_live_session(payload: LiveSessionSummaryRequest) -> dict:
    """Record a single privacy-preserving summary row when a Live Guard session finishes."""
    if payload.frames_scanned <= 0:
        return {"logged": False}
    hw = get_hardware_snapshot()
    score = round(payload.peak_risk_100 if payload.alert_triggered else payload.avg_risk_100, 1)
    level = "HIGH" if payload.alert_triggered else ("MEDIUM" if score >= 45.0 else "LOW")
    mode_zh = "本機攝影機" if payload.mode == "webcam" else "視訊會議螢幕"
    log_investigation_event(
        source="live_guard",
        input_label=f"即時監控:{mode_zh}（共 {payload.frames_scanned} 幀）",
        verdict={
            "final_risk_score_100": score,
            "risk_level": level,
            "attack_pattern_zh": "即時視訊防換臉監控（5 幀平滑防抖）",
            "playbook": {
                "playbook_id": "TW165-LIVE-GUARD" if payload.alert_triggered else "NONE",
                "name_zh": "即時視訊疑似 AI 換臉警報" if payload.alert_triggered else "即時監控正常無異常",
            },
        },
        modality_scores={
            "vision_risk_100": score,
            "audio_risk_100": None,
            "text_risk_100": None,
            "url_risk_100": None,
        },
        latency_ms=round(payload.avg_latency_ms, 2),
        vram_mb=hw["vram_used_mb"],
    )
    return {"logged": True}


@app.get("/api/mobile/pair")
def get_mobile_pair_qr(request: Request) -> dict:
    """Return LAN IPv4 URL + inline base64 PNG QR code for zero-install Mobile Companion PWA."""
    port = request.url.port or 8000
    lan_ip = get_lan_ip()
    mobile_url = f"http://{lan_ip}:{port}/mobile"
    return {
        "lan_ip": lan_ip,
        "port": port,
        "mobile_url": mobile_url,
        "qr_png_b64": build_qr_png_b64(mobile_url),
    }


@app.post("/api/analyze/vision")
async def analyze_vision(
    file: UploadFile = File(...),
    include_overlay: bool = Query(default=True),
) -> dict:
    image = _safe_open_image(await file.read())
    with _INFERENCE_LOCK:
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
    image = _safe_open_image(await file.read())
    with _INFERENCE_LOCK:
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
    raw = _validate_audio_bytes(await file.read())
    try:
        with _INFERENCE_LOCK:
            analysis = audio_engine.analyze_audio_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or unreadable audio format: {exc}")
    return {
        "filename": file.filename,
        "audio_analysis": analysis,
        "hardware": get_hardware_snapshot(),
    }


@app.post("/api/analyze/text")
def analyze_text(payload: TextAnalyzeRequest) -> dict:
    return {
        "scam_analysis": ocr_engine.analyze_text_indicators(payload.text[:MAX_TEXT_CHARS]),
    }


@app.get("/api/audit/recent")
def get_recent_audits(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    events = read_recent_events(limit=limit)
    return {"count": len(events), "events": events}


@app.delete("/api/audit/clear")
def clear_audits() -> dict:
    removed = clear_audit_log()
    return {"status": "cleared", "removed": removed}


@app.get("/api/audit/export.csv")
def download_audit_csv() -> PlainTextResponse:
    return PlainTextResponse(
        content=export_audit_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=scamshield_audit_history.csv"},
    )


@app.get("/api/benchmarks")
def get_all_benchmarks() -> dict:
    def _load(name: str) -> dict | None:
        p = BENCH_DIR / name
        if p.exists():
            with open(p, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return None

    return {
        "v2_meta_fusion_1000": _load("v2_meta_fusion_1000.json"),
        "v22_expr_and_holdout3000": _load("v22_expr_and_holdout3000.json"),
        "stress_robustness_1000": _load("stress_robustness_1000.json"),
        "stress_audio_1200": _load("stress_audio_1200.json"),
        "stress_text_agent_1500": _load("stress_text_agent_1500.json"),
        "v21_cross_dataset": _load("v21_cross_dataset_benchmark.json"),
        "w2_vision": _load("w2_vision_benchmark.json"),
        "w3_multimodal": _load("w3_multimodal_benchmark.json"),
        "w4_agent": _load("w4_agent_benchmark.json"),
        "stress_vision_1000": _load("stress_vision_1000.json"),
        "stress_audio_200": _load("stress_audio_200.json"),
        "stress_audio_600": _load("stress_audio_600.json"),
        "audio_calibration_oof": _load("audio_calibration_oof.json"),
        "stress_text_agent_200": _load("stress_text_agent_200.json"),
        "stress_text_agent_500": _load("stress_text_agent_500.json"),
    }


def _render_demo_screenshot(lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (780, 400), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    for cand in (r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\mingliu.ttc"):
        if Path(cand).exists():
            font = ImageFont.truetype(cand, size=25)
            break
    y = 28
    for line in lines:
        draw.rounded_rectangle([(24, y - 6), (756, y + 38)], radius=10, fill=(255, 255, 255))
        draw.text((40, y), line, fill=(22, 22, 26), font=font)
        y += 62
    return img


def _synth_demo_wav() -> bytes:
    sr = 16000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    sig = 0.35 * np.sin(2 * np.pi * 170.0 * t) + 0.18 * np.sin(2 * np.pi * 340.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@app.post("/api/demo/run/{preset_id}")
def run_live_demo_preset(preset_id: str) -> dict:
    demo_dir = BUNDLE_DIR / "assets" / "demo_samples"
    val_dir = ROOT / "tests" / "samples" / "val20"

    if preset_id == "prosecutor_deepfake":
        img_path = demo_dir / "fake_face.jpg" if (demo_dir / "fake_face.jpg").exists() else (val_dir / "fake_00_lbl0.jpg")
        pil_img = Image.open(img_path) if img_path.exists() else None
        demo_auds = sorted(demo_dir.glob("fake_voice_ai.*")) if demo_dir.exists() else []
        aud_dir = ROOT / "tests" / "samples" / "audio200"
        fallback_auds = sorted(aud_dir.glob("fake_*")) if aud_dir.exists() else []
        if demo_auds:
            aud_bytes = demo_auds[0].read_bytes()
        elif fallback_auds:
            aud_bytes = fallback_auds[0].read_bytes()
        else:
            aud_bytes = _synth_demo_wav()
        with _INFERENCE_LOCK:
            result = verification_agent.investigate(
                image=pil_img,
                audio_bytes=aud_bytes,
                raw_text="我是台北地檢署檢察官，你涉嫌洗錢案偵查不公開，千萬不能告訴家人，請立刻把存款轉到安全監管帳戶！",
                include_overlay=True,
            )
    elif preset_id == "line_investment":
        pil_img = _render_demo_screenshot([
            "陳老師飆股VIP群：今天內線消息保證獲利40%！",
            "請立即登入平台補繳保證金才能出金",
            "專屬連結：http://cathaybkk-vip.xyz/deposit",
            "請轉帳至01234567890123，行員問就說裝潢！",
        ])
        with _INFERENCE_LOCK:
            result = verification_agent.investigate(
                image=pil_img,
                audio_bytes=None,
                raw_text=None,
                include_overlay=True,
            )
    elif preset_id == "benign_family":
        img_path = demo_dir / "real_face.jpg" if (demo_dir / "real_face.jpg").exists() else (val_dir / "real_00_lbl1.jpg")
        pil_img = Image.open(img_path) if img_path.exists() else None
        with _INFERENCE_LOCK:
            result = verification_agent.investigate(
                image=pil_img,
                audio_bytes=None,
                raw_text="媽我晚上七點回家吃飯喔，順便幫你買鮮奶和水果。",
                include_overlay=True,
            )
    else:
        raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_id}")

    hw = get_hardware_snapshot()
    log_investigation_event(
        source=f"demo_{preset_id}",
        input_label=f"演練:{preset_id}",
        verdict=result["verdict"],
        modality_scores=result["modality_scores"],
        latency_ms=result["total_agent_latency_ms"],
        vram_mb=hw["vram_used_mb"],
    )
    return {
        "preset_id": preset_id,
        "investigation": result,
        "hardware": hw,
    }


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/mobile")
    def serve_mobile() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "mobile.html"))

    @app.get("/sw.js")
    def serve_sw() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "sw.js"), media_type="application/javascript")

    @app.get("/manifest.json")
    def serve_manifest() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "manifest.json"), media_type="application/manifest+json")
