"""W4 Verification Suite: 5 Real-World Taiwanese Anti-Scam & Benign Agentic AI Scenarios."""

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

from backend.main import agent_investigate, health


def _load_zh_font(size: int = 26) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\mingliu.ttc"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_scam_screenshot(lines: list[str]) -> bytes:
    img = Image.new("RGB", (780, 420), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)
    font = _load_zh_font(25)
    y = 28
    for line in lines:
        draw.rounded_rectangle([(24, y - 6), (756, y + 38)], radius=10, fill=(255, 255, 255))
        draw.text((40, y), line, fill=(22, 22, 26), font=font)
        y += 62
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def synth_wav() -> bytes:
    sr = 16000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    sig = 0.35 * np.sin(2 * np.pi * 170.0 * t) + 0.18 * np.sin(2 * np.pi * 340.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


async def main() -> None:
    print("=== ScamShield Edge — W4 Agentic AI Verification Suite ===")
    val_dir = ROOT / "tests" / "samples" / "val20"
    fake_face = (val_dir / "fake_00_lbl0.jpg").read_bytes()
    real_face = (val_dir / "real_00_lbl1.jpg").read_bytes()
    wav_bytes = synth_wav()
    inv_png = render_scam_screenshot([
        "陳老師飆股VIP群：今天內線消息保證獲利40%！",
        "請立即登入假冒國泰平台補繳保證金才能出金",
        "連結：http://cathaybkk-vip.xyz/deposit",
        "請轉帳至01234567890123，行員問就說裝潢！",
    ])

    scenarios = [
        {
            "id": "S1_MULTIMODAL_FAKE_PROSECUTOR",
            "desc": "多模態假檢警視訊詐騙（Deepfake 假臉＋合成語音＋假檢察官監管話術）",
            "image": ("fake_face.jpg", fake_face),
            "audio": ("voice.wav", wav_bytes),
            "text": "我是台北地檢署檢察官，你涉嫌洗錢案偵查不公開，千萬不能告訴家人，請立刻把存款轉到安全監管帳戶！",
            "expected_levels": {"CRITICAL"},
            "expected_playbook": "TW165-GOV-02",
        },
        {
            "id": "S2_FAKE_INVESTMENT_SCREENSHOT",
            "desc": "LINE 假投資飆股截圖＋拼寫仿冒釣魚網域 (cathaybkk-vip.xyz)＋人頭帳號",
            "image": ("inv_scam.png", inv_png),
            "audio": None,
            "text": None,
            "expected_levels": {"CRITICAL"},
            "expected_playbook": "TW165-INV-01",
        },
        {
            "id": "S3_PHISHING_SMS_MVDIS",
            "desc": "仿冒監理服務網罰單釣魚簡訊（文字＋高風險網域 mvdis-tw.top）",
            "image": None,
            "audio": None,
            "text": "【監理服務網】您有一筆罰單逾期未繳，請點此立即驗證 http://mvdis-tw.top/pay 否則將凍結帳戶",
            "expected_levels": {"CRITICAL", "HIGH"},
            "expected_playbook": "TW165-PHI-05",
        },
        {
            "id": "S4_BENIGN_REAL_FAMILY",
            "desc": "正常真實人臉＋一般家庭晚餐對話（抗誤報測試）",
            "image": ("real_face.jpg", real_face),
            "audio": None,
            "text": "媽我晚上七點回家吃飯喔，順便幫你買鮮奶和水果。",
            "expected_levels": {"LOW"},
            "expected_playbook": "NONE",
        },
        {
            "id": "S5_OFFICIAL_TW_GOV_WHITELIST",
            "desc": "台灣官方 .gov.tw 正版網域查詢（白名單驗證）",
            "image": None,
            "audio": None,
            "text": "報稅與防詐資訊請直接上財政部 https://etax.nat.gov.tw 或內政部 https://165.npa.gov.tw 查詢。",
            "expected_levels": {"LOW"},
            "expected_playbook": "NONE",
        },
    ]

    passed = 0
    summary_rows = []
    for sc in scenarios:
        img_up = UploadFile(filename=sc["image"][0], file=io.BytesIO(sc["image"][1])) if sc["image"] else None
        aud_up = UploadFile(filename=sc["audio"][0], file=io.BytesIO(sc["audio"][1])) if sc["audio"] else None

        resp = await agent_investigate(
            image=img_up,
            audio=aud_up,
            text=sc["text"],
            include_overlay=False,
        )
        inv = resp["investigation"]
        v = inv["verdict"]
        lvl = v["risk_level"]
        pb = v["playbook"]["playbook_id"]
        ok = (lvl in sc["expected_levels"]) and (pb == sc["expected_playbook"])
        if ok:
            passed += 1

        tools_called = [s["tool_name"] for s in inv["agent_trace"]]
        print(
            f"[{'PASS' if ok else 'FAIL'}] {sc['id']:30s} | score={v['final_risk_score_100']:5.1f} [{lvl:8s}] | "
            f"playbook={pb:12s} | steps={len(inv['agent_trace'])} | {inv['total_agent_latency_ms']:6.1f}ms"
        )
        print(f"       Tools: {' -> '.join(tools_called)}")
        print(f"       Headline: {v['headline_zh']}")

        summary_rows.append(
            {
                "scenario_id": sc["id"],
                "description_zh": sc["desc"],
                "passed": ok,
                "final_risk_score_100": v["final_risk_score_100"],
                "risk_level": lvl,
                "playbook_id": pb,
                "playbook_name_zh": v["playbook"]["name_zh"],
                "attack_pattern_zh": v["attack_pattern_zh"],
                "agent_steps": len(inv["agent_trace"]),
                "tools_chain": tools_called,
                "latency_ms": inv["total_agent_latency_ms"],
            }
        )

    hw = health()["hardware"]
    print(f"\n=== W4 Suite Passed: {passed}/{len(scenarios)} ({passed/len(scenarios)*100:.0f}%) ===")
    print("Hardware:", hw)

    out_path = ROOT / "benchmarks" / "w4_agent_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "pass_rate_pct": round(passed / len(scenarios) * 100.0, 1),
                "passed": passed,
                "total": len(scenarios),
                "hardware": hw,
                "scenarios": summary_rows,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved W4 benchmark -> {out_path}")
    assert passed == len(scenarios), f"Expected all {len(scenarios)} scenarios to pass!"


if __name__ == "__main__":
    asyncio.run(main())
