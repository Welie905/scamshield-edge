"""Real-time cross-vendor hardware telemetry (NVIDIA / AMD / Intel GPU + System RAM)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass

import psutil

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_CACHED_WMI_GPU_NAME: str | None = None
_CACHED_WMI_VRAM_MB: float = 0.0
_SNAPSHOT_LOCK = threading.Lock()
_LAST_SNAPSHOT: dict | None = None
_LAST_SNAPSHOT_TS: float = 0.0


def _detect_windows_gpu_once() -> tuple[str, float]:
    """Fallback GPU detector for AMD / Intel / non-NVIDIA Windows PCs via Registry (instant, zero WMI errors)."""
    global _CACHED_WMI_GPU_NAME, _CACHED_WMI_VRAM_MB
    if _CACHED_WMI_GPU_NAME is not None:
        return _CACHED_WMI_GPU_NAME, _CACHED_WMI_VRAM_MB

    name = "CPU / 整合式繪圖卡"
    vram_mb = 0.0
    try:
        import winreg

        base_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_path) as base_key:
            candidates: list[tuple[str, float]] = []
            for idx in range(8):
                sub = f"{idx:04d}"
                try:
                    with winreg.OpenKey(base_key, sub) as sk:
                        desc, _ = winreg.QueryValueEx(sk, "DriverDesc")
                        mem_val = 0.0
                        for mkey in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                raw_m, _ = winreg.QueryValueEx(sk, mkey)
                                if isinstance(raw_m, int) and raw_m > 0:
                                    mem_val = round(raw_m / (1024 * 1024), 1)
                                    break
                                if isinstance(raw_m, bytes) and len(raw_m) in (4, 8):
                                    mem_val = round(int.from_bytes(raw_m, "little") / (1024 * 1024), 1)
                                    break
                            except OSError:
                                continue
                        if desc and "Basic Display" not in str(desc):
                            candidates.append((str(desc).strip(), mem_val))
                except OSError:
                    continue
            if candidates:
                # Prefer discrete GPU (highest VRAM)
                candidates.sort(key=lambda x: x[1], reverse=True)
                name, vram_mb = candidates[0]
    except Exception:
        pass

    _CACHED_WMI_GPU_NAME = name
    _CACHED_WMI_VRAM_MB = vram_mb
    return name, vram_mb


@dataclass
class HardwareSnapshot:
    gpu_name: str
    vram_used_mb: float
    vram_total_mb: float
    vram_percent: float
    vram_telemetry_supported: bool
    ram_used_gb: float
    ram_total_gb: float
    ram_percent: float


def get_hardware_snapshot(ttl_sec: float = 2.5, force_refresh: bool = False) -> dict:
    """Query live GPU VRAM (NVIDIA via cached nvidia-smi, AMD/Intel via Registry) + system RAM."""
    global _LAST_SNAPSHOT, _LAST_SNAPSHOT_TS
    now = time.monotonic()
    with _SNAPSHOT_LOCK:
        if not force_refresh and _LAST_SNAPSHOT is not None and (now - _LAST_SNAPSHOT_TS) < ttl_sec:
            return dict(_LAST_SNAPSHOT)

    vm = psutil.virtual_memory()
    gpu_name = ""
    vram_used = 0.0
    vram_total = 0.0
    vram_telemetry_supported = False

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
            timeout=3,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) == 3:
            gpu_name = parts[0]
            vram_used = float(parts[1])
            vram_total = float(parts[2])
            vram_telemetry_supported = vram_total > 0
    except Exception:
        pass

    if not gpu_name:
        gpu_name, vram_total = _detect_windows_gpu_once()

    vram_pct = round((vram_used / vram_total) * 100.0, 1) if (vram_telemetry_supported and vram_total > 0) else 0.0

    snap = HardwareSnapshot(
        gpu_name=gpu_name,
        vram_used_mb=round(vram_used, 1),
        vram_total_mb=round(vram_total, 1),
        vram_percent=vram_pct,
        vram_telemetry_supported=vram_telemetry_supported,
        ram_used_gb=round(vm.used / (1024**3), 2),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_percent=round(vm.percent, 1),
    )
    res = asdict(snap)
    with _SNAPSHOT_LOCK:
        _LAST_SNAPSHOT = res
        _LAST_SNAPSHOT_TS = time.monotonic()
    return dict(res)
