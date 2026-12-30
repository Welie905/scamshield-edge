"""Build standalone portable Windows Desktop App v2.0: dist/ScamShieldEdge/ScamShieldEdge.exe.

Uses PyInstaller (--onedir --noconsole) + Windows native Edge WebView2 (pywebview).
Includes:
- Self-trained 28-dim ScamShield Forensic Meta-Fusion ONNX (~3.4 KB)
- Dual Vision FP16 ONNX + Audio Wav2Vec2 FP16 ONNX + RapidOCR
- Bundled imageio-ffmpeg binary for .mp4 Audio-Visual dual-track forensics
- LAN QR-Code Mobile Companion PWA (`frontend/mobile.html`)
End-users simply double-click ScamShieldEdge.exe — no Python, no .bat, no black CMD window!
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_APP = ROOT / "dist" / "ScamShieldEdge"

PROD_MODEL_FILES = [
    "yunet/face_detection_yunet_2023mar.onnx",
    "deepfake_v2/config.json",
    "deepfake_v2/preprocessor_config.json",
    "deepfake_v2/model_fp16.onnx",
    "deepfake_v2/model_int8.onnx",
    "community_forensics/config.json",
    "community_forensics/preprocessor_config.json",
    "community_forensics/model_fp16.onnx",
    "audio_deepfake/config.json",
    "audio_deepfake/preprocessor_config.json",
    "audio_deepfake/model_fp16.onnx",
    "scamshield_meta_fusion.onnx",
    "scamshield_meta_fusion_config.json",
]


def main() -> None:
    pyinstaller_exe = ROOT / ".venv" / "Scripts" / "pyinstaller.exe"
    assert pyinstaller_exe.exists(), f"Missing {pyinstaller_exe}"

    cmd = [
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        "--onedir",
        "--noconsole",
        "--name", "ScamShieldEdge",
        "--icon", str(ROOT / "assets" / "scamshield.ico"),
        "--add-data", f"{ROOT / 'frontend'};frontend",
        "--add-data", f"{ROOT / 'assets'};assets",
        "--collect-all", "rapidocr_onnxruntime",
        "--collect-all", "onnxruntime",
        "--collect-all", "_soundfile_data",
        "--collect-all", "imageio_ffmpeg",
        "--collect-all", "qrcode",
        "--collect-all", "webview",
        "--collect-submodules", "uvicorn",
        "--hidden-import", "backend.main",
        "--hidden-import", "backend.agent_orchestrator",
        "--hidden-import", "backend.agent_tools",
        "--hidden-import", "backend.audio_engine",
        "--hidden-import", "backend.audit_logger",
        "--hidden-import", "backend.deepfake_engine",
        "--hidden-import", "backend.face_detector",
        "--hidden-import", "backend.forensic_features",
        "--hidden-import", "backend.gpu_monitor",
        "--hidden-import", "backend.hardware_profile",
        "--hidden-import", "backend.lan_qr",
        "--hidden-import", "backend.ocr_engine",
        "--hidden-import", "backend.paths",
        "--hidden-import", "backend.risk_scale",
        "--hidden-import", "backend.text_normalizer",
        "--hidden-import", "backend.url_forensics",
        "--hidden-import", "backend.video_engine",
        str(ROOT / "desktop_app.py"),
    ]

    print("=== Building ScamShieldEdge.exe v2.0 via PyInstaller ===")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    print("=== Copying lean offline ONNX models & benchmarks into dist/ScamShieldEdge/ ===")
    for rel in PROD_MODEL_FILES:
        src = ROOT / "models" / rel
        if src.exists():
            dst = DIST_APP / "models" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    bench_dst = DIST_APP / "benchmarks"
    bench_dst.mkdir(parents=True, exist_ok=True)
    for jf in (ROOT / "benchmarks").glob("*.json"):
        shutil.copy2(jf, bench_dst / jf.name)

    exe_path = DIST_APP / "ScamShieldEdge.exe"
    assert exe_path.exists(), "Build finished but ScamShieldEdge.exe not found!"
    total_mb = sum(f.stat().st_size for f in DIST_APP.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"\n[SUCCESS] Standalone Desktop App v2.0 ready!")
    print(f"  Executable: {exe_path}")
    print(f"  Total portable folder size (incl. offline AI models + ffmpeg): {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
