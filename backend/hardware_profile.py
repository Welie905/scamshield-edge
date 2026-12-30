"""Automatic cross-hardware detection and safe execution profile selection.

Ensures ScamShield Edge runs cleanly across diverse consumer & enterprise devices:
- Tier 1 (GPU_DIRECTML_FP16): Windows DX12 GPU (NVIDIA/AMD/Intel) with >= 3 GB VRAM & >= 10 GB RAM
- Tier 2 (GPU_LOW_RESOURCE):  GPU with < 3 GB VRAM or <= 10 GB RAM (prefers INT8 / smaller footprint)
- Tier 3 (CPU_SAFE_FALLBACK): CPU-only PC / older laptops / non-Windows (uses CPU-safe FP32 ONNX)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import onnxruntime as ort

from backend.gpu_monitor import get_hardware_snapshot


@dataclass
class HardwareProfile:
    tier: str  # GPU_DIRECTML_FP16 | GPU_LOW_RESOURCE | CPU_SAFE_FALLBACK
    gpu_name: str
    label_zh: str
    prefer_gpu: bool
    vision_face_variant: str
    vision_scene_variant: str
    audio_variant: str
    cpu_safe_opt_level: bool
    detected_providers: list[str]
    vram_total_mb: float
    ram_total_gb: float


def _short_gpu_name(raw: str) -> str:
    s = raw.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "").replace("(TM)", "").replace("(R)", "").strip()
    return s[:26] if s else "本機 GPU"


def detect_hardware_profile(force_cpu: bool = False) -> HardwareProfile:
    hw = get_hardware_snapshot()
    providers = ort.get_available_providers()
    has_dml = ("DmlExecutionProvider" in providers) and (not force_cpu)
    vram_mb = float(hw.get("vram_total_mb", 0.0))
    ram_gb = float(hw.get("ram_total_gb", 0.0))
    gpu_name = str(hw.get("gpu_name") or "本機 GPU")
    short_gpu = _short_gpu_name(gpu_name)

    if has_dml and (vram_mb >= 3000.0 or vram_mb == 0.0) and ram_gb >= 10.0:
        return HardwareProfile(
            tier="GPU_DIRECTML_FP16",
            gpu_name=gpu_name,
            label_zh=f"{short_gpu} · DirectML FP16",
            prefer_gpu=True,
            vision_face_variant="model_fp16.onnx",
            vision_scene_variant="model_fp16.onnx",
            audio_variant="model_fp16.onnx",
            cpu_safe_opt_level=False,
            detected_providers=providers,
            vram_total_mb=vram_mb,
            ram_total_gb=ram_gb,
        )

    if has_dml:
        return HardwareProfile(
            tier="GPU_LOW_RESOURCE",
            gpu_name=gpu_name,
            label_zh=f"{short_gpu} · 輕量省電模式",
            prefer_gpu=True,
            vision_face_variant="model_int8.onnx",
            vision_scene_variant="model_fp16.onnx",
            audio_variant="model_fp16.onnx",
            cpu_safe_opt_level=False,
            detected_providers=providers,
            vram_total_mb=vram_mb,
            ram_total_gb=ram_gb,
        )

    return HardwareProfile(
        tier="CPU_SAFE_FALLBACK",
        gpu_name="CPU（未啟用獨立顯卡）",
        label_zh="通用 CPU 相容模式（無獨顯降級）",
        prefer_gpu=False,
        vision_face_variant="model_fp16.onnx",
        vision_scene_variant="model_fp16.onnx",
        audio_variant="model_fp16.onnx",
        cpu_safe_opt_level=True,
        detected_providers=providers,
        vram_total_mb=vram_mb,
        ram_total_gb=ram_gb,
    )


def profile_to_dict(profile: HardwareProfile) -> dict:
    return asdict(profile)
