"""Build standalone portable Windows Desktop App v2.4: dist/ScamShieldEdge/ScamShieldEdge.exe.

Uses PyInstaller (`ScamShieldEdge.spec`, portable relative paths) + Windows native Edge WebView2 (pywebview).
Includes:
- Self-trained 28-dim ScamShield Forensic Meta-Fusion ONNX (~3.4 KB)
- Dual Vision FP16 + INT8 ONNX + Audio Wav2Vec2 FP16 ONNX + RapidOCR
- Bundled imageio-ffmpeg binary for LINE .m4a & .mp4 Audio-Visual dual-track forensics
- Tokenized LAN QR-Code Mobile Companion PWA (`frontend/mobile.html`)
End-users simply double-click ScamShieldEdge.exe — no Python, no .bat, no black CMD window!
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_APP = ROOT / "dist" / "ScamShieldEdge"

PROD_MODEL_FILES = [
    "text_semantic/model_int8.onnx",
    "text_semantic/tokenizer.json",
    "text_semantic/head.json",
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
    spec_path = ROOT / "ScamShieldEdge.spec"
    assert pyinstaller_exe.exists(), f"Missing {pyinstaller_exe}"
    assert spec_path.exists(), f"Missing {spec_path}"

    cmd = [
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        str(spec_path),
    ]

    print("=== Building ScamShieldEdge.exe v2.4 via PyInstaller (portable spec) ===")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    print("=== Copying lean offline ONNX models & benchmarks into dist/ScamShieldEdge/ ===")
    for rel in PROD_MODEL_FILES:
        src = ROOT / "models" / rel
        assert src.exists(), f"Missing model file, run scripts/download_models.py --ensure-all: {src}"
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
    print(f"\n[SUCCESS] Standalone Desktop App v2.4 ready!")
    print(f"  Executable: {exe_path}")
    print(f"  Total portable folder size (incl. offline AI models + ffmpeg): {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
