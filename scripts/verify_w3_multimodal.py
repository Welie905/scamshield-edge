"""End-to-end W3 verification: Vision + Audio Deepfake + Traditional Chinese Screenshot OCR on RTX 3050."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import UploadFile
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.main import analyze_audio, analyze_screenshot, analyze_text, health


def _load_zh_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_chat_screenshot(lines: list[str]) -> bytes:
    img = Image.new("RGB", (760, 420), color=(242, 245, 249))
    draw = ImageDraw.Draw(img)
    font = _load_zh_font(26)
    y = 32
    for line in lines:
        draw.rounded_rectangle([(28, y - 8), (732, y + 40)], radius=10, fill=(255, 255, 255))
        draw.text((44, y), line, fill=(25, 25, 28), font=font)
        y += 64
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def synthesize_test_wav(duration_sec: float = 3.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # Synthetic harmonic formant-like speech proxy signal
    sig = (
        0.35 * np.sin(2 * np.pi * 165.0 * t)
        + 0.20 * np.sin(2 * np.pi * 330.0 * t)
        + 0.12 * np.sin(2 * np.pi * 820.0 * t)
        + 0.03 * np.random.default_rng(42).standard_normal(len(t)).astype(np.float32)
    )
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


async def main() -> None:
    print("=== 1. Unified Multimodal /api/health ===")
    h = health()
    print("Version:", h["version"], "| Status:", h["status"])
    print("Audio Model:", h["models"]["audio"])
    print("OCR Model:", h["models"]["ocr"])
    print("Hardware (ALL 3 modalities loaded):", h["hardware"])

    print("\n=== 2. Traditional Chinese Scam Screenshot OCR ===")
    scam_png = render_chat_screenshot([
        "林老師飆股VIP群：今天內線消息保證獲利30%！",
        "請立即點此入金並補繳保證金才能出金",
        "專屬連結：http://tw-stock-vip.xyz/pay",
        "請匯款至 01234567890123，切勿告知銀行行員！",
        "助教專線：0912-345-678",
    ])
    scam_res = await analyze_screenshot(
        file=UploadFile(filename="scam_line.png", file=io.BytesIO(scam_png)),
        include_vision=False,
    )
    ocr_s = scam_res["ocr_analysis"]
    sa = ocr_s["scam_analysis"]
    print(f"OCR Latency: {ocr_s['ocr_latency_ms']} ms | Lines: {ocr_s['line_count']}")
    print(f"Extracted:\n{ocr_s['extracted_text']}")
    print(f"Scam Score: {sa['text_risk_score_100']}/100 [{sa['risk_level']}]")
    print(f"Categories: {[c['label_zh'] for c in sa['matched_categories']]}")
    print(f"Suspicious URLs: {sa['suspicious_urls']}")
    print(f"Phones: {sa['phone_numbers']} | Accounts: {sa['possible_bank_accounts']}")
    assert sa["risk_level"] in ("HIGH", "CRITICAL"), "Expected HIGH/CRITICAL for scam screenshot!"

    benign_png = render_chat_screenshot([
        "媽媽：晚上七點回家吃飯喔",
        "今天有煮你喜歡的紅燒牛肉麵",
        "記得順便買一瓶鮮奶回來",
    ])
    benign_res = await analyze_screenshot(
        file=UploadFile(filename="family_chat.png", file=io.BytesIO(benign_png)),
        include_vision=False,
    )
    bsa = benign_res["ocr_analysis"]["scam_analysis"]
    print(f"\nBenign Chat Score: {bsa['text_risk_score_100']}/100 [{bsa['risk_level']}] ({benign_res['ocr_analysis']['ocr_latency_ms']} ms)")
    assert bsa["risk_level"] == "LOW", "Expected LOW for benign chat!"

    print("\n=== 3. Offline Wav2Vec2 FP16 Audio Deepfake Detection ===")
    wav_bytes = synthesize_test_wav(3.0, 16000)
    aud_res = await analyze_audio(file=UploadFile(filename="sample_3s.wav", file=io.BytesIO(wav_bytes)))
    aa = aud_res["audio_analysis"]
    print(f"Provider: {aa['provider']} | Duration: {aa['duration_sec']}s | Chunks: {aa['chunks_analyzed']}")
    print(f"Audio Fake Prob: {aa['overall_fake_prob']} | Risk: {aa['risk_score_100']}/100 [{aa['risk_level']}]")
    print(f"Audio Total Latency: {aa['total_latency_ms']} ms | Acoustics: {aa['acoustic_forensics']}")
    print("Hardware after ALL 3 modalities:", aud_res["hardware"])

    out_path = ROOT / "benchmarks" / "w3_multimodal_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "hardware_all_models_loaded": aud_res["hardware"],
        "ocr_scam_test": {
            "latency_ms": ocr_s["ocr_latency_ms"],
            "risk_score_100": sa["text_risk_score_100"],
            "risk_level": sa["risk_level"],
            "matched_categories": [c["label_zh"] for c in sa["matched_categories"]],
        },
        "ocr_benign_test": {
            "latency_ms": benign_res["ocr_analysis"]["ocr_latency_ms"],
            "risk_score_100": bsa["text_risk_score_100"],
            "risk_level": bsa["risk_level"],
        },
        "audio_deepfake_3s_test": {
            "provider": aa["provider"],
            "total_latency_ms": aa["total_latency_ms"],
            "chunk_latency_ms": aa["chunk_results"][0]["latency_ms"],
            "model_size_mb": h["models"]["audio"]["size_mb"],
        },
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved W3 multimodal benchmark -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
