"""Offline AI Voice Deepfake Detection Engine (Wav2Vec2 FP16 ONNX on RTX 3050 DirectML GPU)."""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly, welch

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_AUDIO_DIR = MODELS_DIR / "audio_deepfake"


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -40.0, 40.0))
    return 1.0 / (1.0 + float(np.exp(-x)))


# 5-Fold Cross-Validated Platt calibration on 200 real YouTube vs ElevenLabs/Polly/Kokoro/Hume AI clips
# (Fixes upstream label-index inversion [logit[0]=fake, logit[1]=real] & centers operating threshold at 0.50 -> 90.0% OOF Acc, 7.0% FPR)
AUDIO_PLATT_SLOPE = 1.4868
AUDIO_PLATT_INTERCEPT = -3.3317


class AudioDeepfakeEngine:
    """Runs Wav2Vec2-base FP16 ONNX anti-spoofing classifier + acoustic vocoder forensics."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_AUDIO_DIR,
        onnx_filename: str = "model_fp16.onnx",
        prefer_gpu: bool = True,
    ):
        self.model_dir = model_dir
        self.model_path = model_dir / onnx_filename
        if not self.model_path.exists():
            raise FileNotFoundError(f"Audio ONNX model not found: {self.model_path}")

        self.file_size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 2)
        with open(model_dir / "config.json", "r", encoding="utf-8") as fh:
            self.config = json.load(fh)
        with open(model_dir / "preprocessor_config.json", "r", encoding="utf-8") as fh:
            self.preproc = json.load(fh)

        self.target_sr = int(self.preproc.get("sampling_rate", 16000))
        self.fake_index = 1
        for k, v in self.config.get("id2label", {}).items():
            if "fake" in str(v).lower() or "spoof" in str(v).lower():
                self.fake_index = int(k)
                break

        available = ort.get_available_providers()
        if prefer_gpu and "DmlExecutionProvider" in available:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        if providers[0] == "CPUExecutionProvider":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        else:
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        except Exception:
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32

        # Warmup with 1 second of silence
        dummy = np.zeros((1, self.target_sr), dtype=self.input_dtype)
        self.session.run(None, {self.input_name: dummy})

    def metadata(self) -> dict:
        return {
            "name": f"Wav2Vec2-AudioDeepfake ({self.model_path.name})",
            "source": "ai8shiro/deepfake-audio-wav2vec2-ONNX",
            "provider": self.active_provider,
            "size_mb": self.file_size_mb,
            "sampling_rate": self.target_sr,
        }

    def _load_and_resample(self, audio_bytes: bytes) -> tuple[np.ndarray, int, float]:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1).astype(np.float32)
        duration_sec = round(len(mono) / float(max(1, sr)), 2)

        if sr != self.target_sr and len(mono) > 0:
            gcd = math.gcd(sr, self.target_sr)
            mono = resample_poly(mono, self.target_sr // gcd, sr // gcd).astype(np.float32)
        return mono, sr, duration_sec

    @staticmethod
    def _acoustic_forensics(waveform: np.ndarray, sr: int) -> dict:
        """Compute interpretable spectral indicators of AI neural vocoders."""
        if len(waveform) < 512:
            return {"rms_db": -60.0, "spectral_flatness": 0.0, "high_freq_ratio": 0.0}

        rms = float(np.sqrt(np.mean(waveform**2)) + 1e-9)
        rms_db = round(20.0 * math.log10(rms), 2)

        freqs, psd = welch(waveform, fs=sr, nperseg=min(1024, len(waveform)))
        psd = np.maximum(psd, 1e-12)
        geo_mean = float(np.exp(np.mean(np.log(psd))))
        arith_mean = float(np.mean(psd))
        flatness = round(geo_mean / max(arith_mean, 1e-12), 4)

        total_energy = float(np.sum(psd))
        high_energy = float(np.sum(psd[freqs >= 4000.0]))
        high_ratio = round(high_energy / max(total_energy, 1e-12), 4)

        return {
            "rms_db": rms_db,
            "spectral_flatness": flatness,
            "high_freq_ratio_gt4khz": high_ratio,
        }

    def _normalize_chunk(self, chunk: np.ndarray) -> np.ndarray:
        if self.preproc.get("do_normalize", True):
            mean = float(np.mean(chunk))
            std = float(np.std(chunk))
            if std > 1e-6:
                chunk = (chunk - mean) / std
            else:
                chunk = chunk - mean
        return np.ascontiguousarray(chunk[None, :], dtype=self.input_dtype)

    @staticmethod
    def _risk_level(score: float) -> str:
        if score >= 0.80:
            return "CRITICAL"
        if score >= 0.60:
            return "HIGH"
        if score >= 0.35:
            return "MEDIUM"
        return "LOW"

    def analyze_audio_bytes(self, audio_bytes: bytes, max_chunks: int = 3, chunk_sec: float = 5.0) -> dict:
        t0 = time.perf_counter()
        waveform, orig_sr, duration_sec = self._load_and_resample(audio_bytes)

        # Pad short clips to at least 1 second for Wav2Vec2 conv receptive field
        min_len = self.target_sr
        if len(waveform) < min_len:
            waveform = np.pad(waveform, (0, min_len - len(waveform)))

        chunk_len = int(self.target_sr * chunk_sec)
        chunks: list[np.ndarray] = []
        for start in range(0, len(waveform), chunk_len):
            seg = waveform[start : start + chunk_len]
            if len(seg) < min_len and chunks:
                break
            if len(seg) < min_len:
                seg = np.pad(seg, (0, min_len - len(seg)))
            chunks.append(seg)
            if len(chunks) >= max_chunks:
                break

        chunk_scores: list[dict] = []
        raw_diffs: list[float] = []
        for idx, seg in enumerate(chunks):
            inp = self._normalize_chunk(seg)
            t_inf = time.perf_counter()
            logits = np.asarray(self.session.run(None, {self.input_name: inp})[0], dtype=np.float32).reshape(-1)
            inf_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
            # Calibrated logit difference (index 0 = spoof/fake, index 1 = bonafide/real)
            logit_diff = float(logits[0] - logits[1]) if logits.size >= 2 else float(logits[0])
            raw_diffs.append(logit_diff)
            fake_p = round(_sigmoid(AUDIO_PLATT_SLOPE * logit_diff + AUDIO_PLATT_INTERCEPT), 4)
            chunk_scores.append(
                {
                    "chunk_index": idx,
                    "start_sec": round(idx * chunk_sec, 1),
                    "end_sec": round(idx * chunk_sec + len(seg) / float(self.target_sr), 1),
                    "fake_prob": fake_p,
                    "latency_ms": inf_ms,
                }
            )

        # Conservative fusion in logit space then Platt-calibrated probability
        fused_diff = 0.65 * max(raw_diffs) + 0.35 * float(np.mean(raw_diffs))
        overall_fake = round(_sigmoid(AUDIO_PLATT_SLOPE * fused_diff + AUDIO_PLATT_INTERCEPT), 4)
        acoustics = self._acoustic_forensics(waveform[: chunk_len * max_chunks], self.target_sr)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "overall_fake_prob": overall_fake,
            "risk_score_100": round(overall_fake * 100.0, 1),
            "risk_level": self._risk_level(overall_fake),
            "original_sample_rate": orig_sr,
            "duration_sec": duration_sec,
            "chunks_analyzed": len(chunk_scores),
            "chunk_results": chunk_scores,
            "acoustic_forensics": acoustics,
            "provider": self.active_provider,
            "total_latency_ms": total_ms,
        }
