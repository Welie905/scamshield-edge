"""ScamShield Edge — Standalone Native Windows Desktop Application (pywebview + Edge WebView2).

Features:
- Zero black console window, zero browser address bar — feels like a true native Windows security app.
- Instant (< 0.5s) visual splash screen with real-time startup & first-run model download progress.
- Automatically picks a free localhost port (zero port conflict).
- Cleanly shuts down the AI inference server and frees RTX GPU VRAM on window close.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
import webview

from backend.paths import APP_DIR, MODELS_DIR

REQUIRED_MODELS: list[tuple[str, str, str]] = [
    ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", "yunet/face_detection_yunet_2023mar.onnx"),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "config.json", "deepfake_v2/config.json"),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "preprocessor_config.json", "deepfake_v2/preprocessor_config.json"),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "onnx/model_fp16.onnx", "deepfake_v2/model_fp16.onnx"),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "config.json", "community_forensics/config.json"),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "preprocessor_config.json", "community_forensics/preprocessor_config.json"),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "onnx/model_fp16.onnx", "community_forensics/model_fp16.onnx"),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "config.json", "audio_deepfake/config.json"),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "preprocessor_config.json", "audio_deepfake/preprocessor_config.json"),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "onnx/model_fp16.onnx", "audio_deepfake/model_fp16.onnx"),
]

SPLASH_HTML = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0b0f17;
    color: #e8eef8;
    font-family: "Segoe UI", "Microsoft JhengHei", sans-serif;
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
  }
  .card {
    width: 480px;
    background: #121824;
    border: 1px solid #253247;
    border-radius: 14px;
    padding: 36px 32px;
    text-align: center;
  }
  .shield {
    width: 68px;
    height: 68px;
    margin: 0 auto 18px;
    border-radius: 16px;
    background: #0f2942;
    border: 2px solid #38bdf8;
    display: grid;
    place-items: center;
    font-size: 28px;
    font-weight: 800;
    color: #34d399;
  }
  h1 { font-size: 1.4rem; margin-bottom: 6px; }
  .sub { font-size: 0.86rem; color: #8fa1bc; margin-bottom: 24px; }
  .bar-bg {
    height: 8px;
    background: #1d283a;
    border-radius: 99px;
    overflow: hidden;
    margin-bottom: 12px;
  }
  .bar-fill {
    height: 100%;
    width: 12%;
    background: #38bdf8;
    border-radius: 99px;
    transition: width 0.35s ease;
  }
  .status { font-size: 0.86rem; color: #cbd5e1; min-height: 22px; }
  .err { color: #f87171; margin-top: 10px; font-size: 0.82rem; white-space: pre-wrap; }
</style>
</head>
<body>
  <div class="card">
    <div class="shield">SE</div>
    <h1>ScamShield Edge</h1>
    <p class="sub">離線輕量化多模態反詐騙 × Agentic AI 守護軟體</p>
    <div class="bar-bg"><div class="bar-fill" id="bar"></div></div>
    <div class="status" id="status">正在初始化本機安全環境...</div>
    <div class="err" id="err"></div>
  </div>
  <script>
    window.setSplashProgress = function(pct, msg) {
      document.getElementById("bar").style.width = pct + "%";
      document.getElementById("status").textContent = msg;
    };
    window.setSplashError = function(msg) {
      document.getElementById("bar").style.background = "#f87171";
      document.getElementById("err").textContent = msg;
    };
  </script>
</body>
</html>
"""


def find_free_port(preferred: int = 8000) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8765


def ensure_models_with_progress(update_fn) -> None:
    missing = [(r, rem, loc) for (r, rem, loc) in REQUIRED_MODELS if not (MODELS_DIR / loc).exists()]
    if not missing:
        update_fn(35, "已確認離線 AI 模型齊全，正在偵測顯卡與硬體規格...")
        return

    for idx, (repo, remote_path, local_rel) in enumerate(missing, 1):
        dest = MODELS_DIR / local_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        pct = 15 + int((idx - 1) / len(missing) * 40)
        update_fn(pct, f"首次啟動：正在下載離線模型 ({idx}/{len(missing)}) {dest.name}...")
        url = f"https://huggingface.co/{repo}/resolve/main/{remote_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-Desktop/1.2"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as fh:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
    update_fn(55, "離線模型下載完成！正在啟動本機 AI 推論引擎...")


def main() -> None:
    # Ensure working directory is APP_DIR so relative paths stay consistent
    os.chdir(str(APP_DIR))
    port = find_free_port(8000)
    server_holder: dict[str, uvicorn.Server | None] = {"server": None}

    window = webview.create_window(
        title="ScamShield Edge v2.3 — 離線多模態反詐騙 AI 守護軟體",
        html=SPLASH_HTML,
        width=1380,
        height=880,
        min_size=(960, 660),
        background_color="#0b0f17",
    )

    def update_splash(pct: int, msg: str) -> None:
        try:
            window.evaluate_js(f"window.setSplashProgress({int(pct)}, {json.dumps(msg)});")
        except Exception:
            pass

    def show_error(msg: str) -> None:
        try:
            window.evaluate_js(f"window.setSplashError({json.dumps(msg)});")
        except Exception:
            pass

    def bootstrap_backend() -> None:
        try:
            update_splash(15, "正在檢查本機離線 AI 模型...")
            ensure_models_with_progress(update_splash)

            update_splash(62, "正在載入視覺、語音與繁中 OCR 離線引擎...")
            # Import FastAPI app lazily AFTER splash screen is already visible (< 0.5s instant UX!)
            from backend.main import app as fastapi_app

            update_splash(88, f"正在啟動本機與區網安全守護服務 (0.0.0.0:{port})...")
            config = uvicorn.Config(
                fastapi_app,
                host="0.0.0.0",
                port=port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            server_holder["server"] = server

            t_srv = threading.Thread(target=server.run, daemon=True)
            t_srv.start()

            # Wait until /api/health responds 200 (bypass any OS HTTP proxy for 127.0.0.1)
            health_url = f"http://127.0.0.1:{port}/api/health"
            local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(120):
                try:
                    with local_opener.open(health_url, timeout=1.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.25)

            update_splash(100, "啟動完成！正在開啟 ScamShield Edge 守護台...")
            time.sleep(0.25)
            window.load_url(f"http://127.0.0.1:{port}/")
        except Exception as exc:
            show_error(f"啟動失敗：{exc}\n\n請確認磁碟空間與網路（首次下載模型需要網路）。")

    def on_closed() -> None:
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    window.events.closed += on_closed
    webview.start(bootstrap_backend, gui="edgechromium")
    # Force clean exit to release DirectML GPU VRAM immediately
    os._exit(0)


if __name__ == "__main__":
    main()
