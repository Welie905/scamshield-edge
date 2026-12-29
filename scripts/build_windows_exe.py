"""Build standalone portable Windows Desktop App: dist/ScamShieldEdge/ScamShieldEdge.exe.

Uses PyInstaller (--onedir --noconsole) + Windows native Edge WebView2 (pywebview).
End-users simply double-click ScamShieldEdge.exe — no Python, no .bat, no black CMD window!
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_APP = ROOT / "dist" / "ScamShieldEdge"

# Only copy the lean production models (skip unused FP32/INT8 benchmark variants to keep portable build compact)
PROD_MODEL_FILES = [
    "yunet/face_detection_yunet_2023mar.onnx",
    "deepfake_v2/config.json",
    "deepfake_v2/preprocessor_config.json",
    "deepfake_v2/model_fp16.onnx",
    "community_forensics/config.json",
    "community_forensics/preprocessor_config.json",
    "community_forensics/model_fp16.onnx",
    "audio_deepfake/config.json",
    "audio_deepfake/preprocessor_config.json",
    "audio_deepfake/model_fp16.onnx",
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
        "--collect-all", "webview",
        "--collect-submodules", "uvicorn",
        "--hidden-import", "backend.main",
        "--hidden-import", "backend.agent_orchestrator",
        "--hidden-import", "backend.agent_tools",
        "--hidden-import", "backend.audio_engine",
        "--hidden-import", "backend.audit_logger",
        "--hidden-import", "backend.deepfake_engine",
        "--hidden-import", "backend.face_detector",
        "--hidden-import", "backend.gpu_monitor",
        "--hidden-import", "backend.hardware_profile",
        "--hidden-import", "backend.ocr_engine",
        "--hidden-import", "backend.paths",
        str(ROOT / "desktop_app.py"),
    ]

    print("=== Building ScamShieldEdge.exe via PyInstaller ===")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    # Copy lean production models & benchmark JSONs alongside ScamShieldEdge.exe for 100% offline first-run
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
    print(f"\n[SUCCESS] Standalone Desktop App ready!")
    print(f"  Executable: {exe_path}")
    print(f"  Total portable folder size (incl. all 3 offline AI models): {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
