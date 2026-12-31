# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "frontend"), "frontend"),
    (str(ROOT / "assets"), "assets"),
]
binaries = []
hiddenimports = [
    "backend.main",
    "backend.agent_orchestrator",
    "backend.agent_tools",
    "backend.audio_engine",
    "backend.audit_logger",
    "backend.deepfake_engine",
    "backend.face_detector",
    "backend.forensic_features",
    "backend.gpu_monitor",
    "backend.hardware_profile",
    "backend.lan_qr",
    "backend.ocr_engine",
    "backend.paths",
    "backend.risk_scale",
    "backend.text_normalizer",
    "backend.text_semantic",
    "backend.url_forensics",
    "backend.video_engine",
]
hiddenimports += collect_submodules("uvicorn")

for pkg in (
    "rapidocr_onnxruntime",
    "onnxruntime",
    "_soundfile_data",
    "imageio_ffmpeg",
    "qrcode",
    "tokenizers",
    "webview",
):
    tmp_ret = collect_all(pkg)
    datas += tmp_ret[0]
    binaries += tmp_ret[1]
    hiddenimports += tmp_ret[2]

a = Analysis(
    [str(ROOT / "desktop_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ScamShieldEdge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(ROOT / "assets" / "scamshield.ico")],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ScamShieldEdge",
)
