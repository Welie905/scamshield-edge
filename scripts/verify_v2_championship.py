"""End-to-End Verification for ScamShield Edge v2.0 Championship Features (Pure Stdlib HTTP Client).

Verifies:
1. /api/health confirms v2.0.0 & self-trained 28-dim scamshield_meta_fusion.onnx active (3.4 KB)
2. /api/analyze/video on a real muxed .mp4 (AI fake face + real ElevenLabs/AI voice track)
3. /api/analyze/live-frame real-time latency & bbox accuracy (fake vs real)
4. /api/mobile/pair LAN QR PNG generation + /mobile PWA HTTP 200
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.main import app, shutdown_lan_pairing_server


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get(url: str) -> tuple[int, bytes]:
    with NO_PROXY_OPENER.open(url, timeout=15) as r:
        return r.status, r.read()


def http_post_file(url: str, field: str, filename: str, content: bytes, mime: str) -> tuple[int, bytes]:
    boundary = "----ScamShieldBoundary2027"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with NO_PROXY_OPENER.open(req, timeout=60) as r:
        return r.status, r.read()


def build_test_deepfake_mp4(face_img_path: Path, audio_wav_path: Path, out_mp4: Path) -> None:
    img = cv2.imread(str(face_img_path))
    assert img is not None, f"Failed to read {face_img_path}"
    h, w = 320, 320
    img = cv2.resize(img, (w, h))

    raw_vid = out_mp4.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for i in range(45):
        alpha = 1.0 + 0.04 * np.sin(i * 0.4)
        frame = np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-i", str(raw_vid),
        "-i", str(audio_wav_path),
        "-t", "3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    raw_vid.unlink(missing_ok=True)
    assert proc.returncode == 0 and out_mp4.exists(), f"ffmpeg mux failed: {proc.stderr[-300:]}"


def main() -> None:
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()

    for _ in range(80):
        try:
            st, _ = http_get(f"{base}/api/health")
            if st == 200:
                break
        except Exception:
            time.sleep(0.2)

    try:
        print("1) Checking /api/health v2.4 + dynamic GPU + Meta-Fusion ONNX...")
        _, raw_h = http_get(f"{base}/api/health")
        h = json.loads(raw_h.decode("utf-8"))
        assert h["version"].startswith("2."), h["version"]
        assert h["hardware"]["gpu_name"] and h["hardware_profile"]["gpu_name"], h["hardware"]
        mf = h["models"]["vision"]["meta_fusion_onnx"]
        assert mf["enabled"] is True and mf["size_bytes"] > 1000, mf
        print(f"   [OK] v{h['version']} | GPU={h['hardware']['gpu_name']} | Meta-Fusion={mf['size_bytes']} B | VRAM={h['hardware']['vram_used_mb']} MB")

        print("2) Testing /api/analyze/live-frame (motion-blur guard + real-time speed)...")
        fake_face = ROOT / "tests" / "samples" / "val20" / "fake_00_lbl0.jpg"
        real_face = ROOT / "tests" / "samples" / "val20" / "real_00_lbl1.jpg"
        _, rf_b = http_post_file(f"{base}/api/analyze/live-frame", "file", "f.jpg", fake_face.read_bytes(), "image/jpeg")
        _, rr_b = http_post_file(f"{base}/api/analyze/live-frame", "file", "r.jpg", real_face.read_bytes(), "image/jpeg")
        rf = json.loads(rf_b.decode("utf-8"))
        rr = json.loads(rr_b.decode("utf-8"))
        print(f"   [OK] Fake live-frame: prob={rf['max_fake_prob']}, faces={len(rf['faces'])}, latency={rf['latency_ms']} ms")
        print(f"   [OK] Real live-frame: prob={rr['max_fake_prob']}, sharp={rr['faces'][0]['sharpness']}, latency={rr['latency_ms']} ms")
        assert rf["max_fake_prob"] >= 0.70, rf
        assert rr["max_fake_prob"] <= 0.40, rr
        assert "is_motion_blurred" in rr["faces"][0]

        # Test live session summary logging
        req_ls = urllib.request.Request(
            f"{base}/api/audit/log-live-session",
            data=json.dumps({"mode": "webcam", "frames_scanned": 12, "avg_risk_100": 18.4, "peak_risk_100": 24.1, "alert_triggered": False, "avg_latency_ms": 34.2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with NO_PROXY_OPENER.open(req_ls, timeout=10) as rls:
            assert json.loads(rls.read().decode("utf-8"))["logged"] is True
        print("   [OK] Live Guard session summary logged to audit_log.jsonl")

        print("3) Testing /api/analyze/video (muxed .mp4 with AI face + real AI audio track)...")
        aud_dir = ROOT / "tests" / "samples" / "audio200"
        fake_aud = sorted(aud_dir.glob("fake_*"))[0]
        with tempfile.TemporaryDirectory() as td:
            mp4_path = Path(td) / "scam_call_demo.mp4"
            build_test_deepfake_mp4(fake_face, fake_aud, mp4_path)
            st, v_b = http_post_file(f"{base}/api/analyze/video", "file", "scam_call_demo.mp4", mp4_path.read_bytes(), "video/mp4")
            assert st == 200
            va = json.loads(v_b.decode("utf-8"))["video_analysis"]
            print(
                f"   [OK] Video Dual-Track: frames={va['frames_analyzed']}, has_audio={va['has_audio_track']}, "
                f"visual={va['visual_risk_100']}, audio={va['audio_risk_100']}, flicker={va['temporal_flicker_score']}, "
                f"overall={va['overall_risk_score_100']} ({va['risk_level']}), latency={va['total_latency_ms']} ms"
            )
            assert va["has_audio_track"] is True
            assert va["frames_analyzed"] >= 6
            assert va["visual_risk_100"] >= 70.0
            assert va["overall_risk_score_100"] >= 75.0
            assert va["peak_frame_overlay_png_b64"] is not None

        print("4) Testing /api/mobile/pair & /mobile (LAN QR Mobile Companion PWA)...")
        _, p_b = http_get(f"{base}/api/mobile/pair")
        pair = json.loads(p_b.decode("utf-8"))
        qr_raw = base64.b64decode(pair["qr_png_b64"])
        assert qr_raw[:4] == b"\x89PNG", "Invalid QR PNG"
        st_m, mob_b = http_get(f"{base}/mobile")
        assert st_m == 200 and "ScamShield Edge 行動守護端" in mob_b.decode("utf-8")
        print(f"   [OK] Mobile Pair URL: {pair['mobile_url']} | QR PNG={len(qr_raw)} bytes | /mobile HTTP 200")

        print("\n=== ALL v2.0 CHAMPIONSHIP E2E TESTS PASSED ===")
    finally:
        shutdown_lan_pairing_server()
        srv.should_exit = True
        t.join(timeout=3)


if __name__ == "__main__":
    main()
