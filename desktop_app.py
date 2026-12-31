"""ScamShield Edge — Standalone Native Windows Desktop Application (pywebview + Edge WebView2, v2.4).

Features:
- Zero black console window, zero browser address bar — native Windows security app UX.
- Instant (< 0.5s) visual splash screen with atomic `.part` model download & integrity check.
- Binds strictly to `127.0.0.1` by default (zero public Wi-Fi exposure unless LAN QR pairing is enabled).
- Cleanly shuts down the AI inference server and frees GPU VRAM on window close.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
import webview

from backend.paths import APP_DIR, MODELS_DIR

# (repo_id, remote_path, local_rel, min_valid_bytes, optional)
REQUIRED_MODELS: list[tuple[str, str, str, int, bool]] = [
    ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", "yunet/face_detection_yunet_2023mar.onnx", 100_000, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "config.json", "deepfake_v2/config.json", 128, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "preprocessor_config.json", "deepfake_v2/preprocessor_config.json", 128, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "onnx/model_fp16.onnx", "deepfake_v2/model_fp16.onnx", 50_000_000, False),
    ("onnx-community/Deep-Fake-Detector-v2-Model-ONNX", "onnx/model_int8.onnx", "deepfake_v2/model_int8.onnx", 20_000_000, True),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "config.json", "community_forensics/config.json", 128, False),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "preprocessor_config.json", "community_forensics/preprocessor_config.json", 128, False),
    ("onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX", "onnx/model_fp16.onnx", "community_forensics/model_fp16.onnx", 20_000_000, False),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "config.json", "audio_deepfake/config.json", 128, False),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "preprocessor_config.json", "audio_deepfake/preprocessor_config.json", 64, False),
    ("ai8shiro/deepfake-audio-wav2vec2-ONNX", "onnx/model_fp16.onnx", "audio_deepfake/model_fp16.onnx", 50_000_000, False),
    ("Xenova/multilingual-e5-small", "onnx/model_int8.onnx", "text_semantic/model_int8.onnx", 100_000_000, False),
    ("Xenova/multilingual-e5-small", "tokenizer.json", "text_semantic/tokenizer.json", 10_000_000, False),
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
    <h1>ScamShield Edge v2.4</h1>
    <p class="sub">離線輕量化多模態反詐騙 × 動態查證守護軟體</p>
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


def is_model_file_valid(path: Path, min_valid_bytes: int) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size >= min_valid_bytes


def atomic_download_file(url: str, dest: Path, min_valid_bytes: int, timeout: int = 180) -> None:
    """Download to a temporary `.part` file, verify size/Content-Length, and atomically rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-Desktop/2.4"})
        written = 0
        expected = 0
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part_path, "wb") as fh:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                expected = int(cl)
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
            fh.flush()
            os.fsync(fh.fileno())

        if expected > 0 and written != expected:
            raise IOError(f"下載檔案不完整 ({dest.name}: 預期 {expected} bytes，實收 {written} bytes)")
        if written < min_valid_bytes:
            raise IOError(f"下載檔案大小異常 ({dest.name}: {written} bytes < {min_valid_bytes} bytes)")

        os.replace(part_path, dest)
    except Exception:
        try:
            part_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def ensure_models_with_progress(update_fn, models_dir: Path = MODELS_DIR) -> None:
    missing = [
        (r, rem, loc, min_b, opt)
        for (r, rem, loc, min_b, opt) in REQUIRED_MODELS
        if not is_model_file_valid(models_dir / loc, min_b)
    ]
    if not missing:
        update_fn(35, "已確認離線 AI 模型齊全，正在偵測顯卡與硬體規格...")
        return

    for idx, (repo, remote_path, local_rel, min_b, is_optional) in enumerate(missing, 1):
        dest = models_dir / local_rel
        pct = 15 + int((idx - 1) / len(missing) * 40)
        update_fn(pct, f"首次啟動：正在下載離線模型 ({idx}/{len(missing)}) {dest.name}...")
        url = f"https://huggingface.co/{repo}/resolve/main/{remote_path}"
        try:
            atomic_download_file(url, dest, min_valid_bytes=min_b)
        except Exception:
            if is_optional and is_model_file_valid(dest.parent / "model_fp16.onnx", 20_000_000):
                # Optional INT8 variant failed; FP16 fallback is already validated on disk
                continue
            raise
    update_fn(55, "離線模型下載與完整性驗證完成！正在啟動本機 AI 推論引擎...")


def main() -> None:
    os.chdir(str(APP_DIR))
    port = find_free_port(8000)
    server_holder: dict[str, uvicorn.Server | None] = {"server": None}

    window = webview.create_window(
        title="ScamShield Edge v2.4 — 離線輕量化多模態反詐騙 AI 守護軟體",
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
            update_splash(15, "正在檢查本機離線 AI 模型完整性...")
            ensure_models_with_progress(update_splash)

            update_splash(62, "正在載入視覺、語音與繁中 OCR 離線引擎...")
            from backend.main import app as fastapi_app

            update_splash(88, f"正在啟動本機安全守護服務 (127.0.0.1:{port})...")
            config = uvicorn.Config(
                fastapi_app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            server_holder["server"] = server

            t_srv = threading.Thread(target=server.run, daemon=True)
            t_srv.start()

            health_url = f"http://127.0.0.1:{port}/api/health"
            local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            server_ready = False
            for _ in range(120):
                if not t_srv.is_alive():
                    break
                try:
                    with local_opener.open(health_url, timeout=1.5) as r:
                        if r.status == 200:
                            server_ready = True
                            break
                except Exception:
                    time.sleep(0.25)

            if not server_ready:
                show_error(
                    "啟動失敗：本機 AI 推論服務未能在時限內就緒。\n"
                    "請確認系統可用記憶體充足（建議至少 2 GB 可用 RAM），或檢查防毒軟體是否阻擋本機埠連線。"
                )
                return

            update_splash(100, "啟動完成！正在開啟 ScamShield Edge 守護台...")
            time.sleep(0.25)
            window.load_url(f"http://127.0.0.1:{port}/")
        except Exception as exc:
            show_error(f"啟動失敗：{exc}\n\n請確認磁碟空間與網路（首次下載模型需要網路，中斷可重新開啟自動續傳修復）。")

    def on_closed() -> None:
        try:
            from backend.main import shutdown_lan_pairing_server

            shutdown_lan_pairing_server()
        except Exception:
            pass
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    window.events.closed += on_closed
    webview.start(bootstrap_backend, gui="edgechromium")
    os._exit(0)


if __name__ == "__main__":
    main()
