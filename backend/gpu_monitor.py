"""Real-time hardware telemetry (RTX 3050 VRAM + System RAM) for Edge AI verification."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass

import psutil


@dataclass
class HardwareSnapshot:
    gpu_name: str
    vram_used_mb: float
    vram_total_mb: float
    vram_percent: float
    ram_used_gb: float
    ram_total_gb: float
    ram_percent: float


def get_hardware_snapshot() -> dict:
    """Query live NVIDIA GPU VRAM via nvidia-smi and system RAM via psutil."""
    vm = psutil.virtual_memory()
    gpu_name = "Unknown GPU"
    vram_used = 0.0
    vram_total = 0.0

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) == 3:
            gpu_name = parts[0]
            vram_used = float(parts[1])
            vram_total = float(parts[2])
    except Exception:
        pass

    vram_pct = round((vram_used / vram_total) * 100.0, 1) if vram_total > 0 else 0.0

    snap = HardwareSnapshot(
        gpu_name=gpu_name,
        vram_used_mb=round(vram_used, 1),
        vram_total_mb=round(vram_total, 1),
        vram_percent=vram_pct,
        ram_used_gb=round(vm.used / (1024**3), 2),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_percent=round(vm.percent, 1),
    )
    return asdict(snap)
