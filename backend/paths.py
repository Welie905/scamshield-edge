"""Unified path resolution for both source runs and frozen PyInstaller Windows .exe builds."""

from __future__ import annotations

import sys
from pathlib import Path


def get_app_dir() -> Path:
    """Writable directory alongside ScamShieldEdge.exe (for models/, logs/, benchmarks/)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_bundle_dir() -> Path:
    """Read-only bundled resources directory (for frontend/, assets/)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_DIR = get_app_dir()
BUNDLE_DIR = get_bundle_dir()
MODELS_DIR = APP_DIR / "models"
LOGS_DIR = APP_DIR / "logs"
BENCH_DIR = APP_DIR / "benchmarks"
FRONTEND_DIR = BUNDLE_DIR / "frontend" if (BUNDLE_DIR / "frontend").exists() else (APP_DIR / "frontend")
ASSETS_DIR = BUNDLE_DIR / "assets" if (BUNDLE_DIR / "assets").exists() else (APP_DIR / "assets")
