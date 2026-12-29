"""Verify v1.1 Commercial UX Fixes: Tall LINE Backup Screenshot (0 false alarm + fast OCR) & History/CSV."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.main import download_audit_csv, get_recent_audits, verification_agent


def main() -> None:
    # 1. Simulate tall 1170x2532 LINE Backup/Migration Screenshot (0 faces, 7 UI text lines)
    img = Image.new("RGB", (1170, 2532), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(r"C:\Windows\Fonts\msjh.ttc", size=40)
    lines = [
        "LINE 移動帳號與聊天記錄備份",
        "Google 雲端硬碟備份狀態：上次備份 2026/12/29",
        "備份啟用碼：已設定（換機時可還原 14 天以上記錄）",
        "請確認您的電話號碼與電子郵件已綁定完成",
        "備份檔案大小：1.24 GB",
        "立刻進行聊天記錄備份",
        "使用行動條碼輕鬆移動帳號",
    ]
    y = 140
    for ln in lines:
        draw.text((80, y), ln, fill=(30, 30, 35), font=font)
        y += 140

    res = verification_agent.investigate(image=img, include_overlay=False)
    v = res["verdict"]
    ocr_ms = res["details"]["ocr"]["ocr_latency_ms"]
    tools = [s["tool_name"] for s in res["agent_trace"]]

    print("=== 1. Tall 1170x2532 LINE Backup Screenshot ===")
    print(f"Score: {v['final_risk_score_100']}/100 [{v['risk_level']}] | Total: {res['total_agent_latency_ms']} ms | OCR: {ocr_ms} ms")
    print("Tools:", " -> ".join(tools))
    assert "ui_screenshot_context_guard" in tools, "Expected ui_screenshot_context_guard to trigger!"
    assert v["risk_level"] == "LOW" and v["final_risk_score_100"] == 0.0, f"Expected 0.0 LOW, got {v['final_risk_score_100']} {v['risk_level']}"
    assert res["total_agent_latency_ms"] < 4000, f"Expected <4s on tall screenshot, got {res['total_agent_latency_ms']} ms"

    # 2. Verify History & CSV Export
    hist = get_recent_audits(limit=20)
    csv_text = download_audit_csv().body.decode("utf-8")
    print(f"=== 2. Audit History & CSV === count={hist['count']} | CSV lines={len(csv_text.splitlines())}")
    assert hist["count"] >= 1
    assert "scam" in csv_text.lower() or "檢測時間" in csv_text
    print("[PASS] v1.1 Commercial UX, Tall Screenshot Speed, Zero-FP UI Guard & History CSV all verified!")


if __name__ == "__main__":
    main()
