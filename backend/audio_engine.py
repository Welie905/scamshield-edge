"""Offline AI Voice Deepfake Detection Engine (Wav2Vec2 FP16 ONNX on DirectML GPU / CPU, v2.4).

Enhancements over v2.2:
1. Native `.m4a` / `.aac` / `.mp3` / `.amr` / `.webm` support (LINE voice notes & mobile recordings)
   via automatic bundled `imageio-ffmpeg` fallback when `libsndfile` cannot decode the container.
2. Full-timeline uniform chunk sampling across long phone recordings (beginning / middle / end)
   instead of inspecting only the first 15 seconds, reporting exact `analyzed_duration_sec`.
3. Strict 5-Fold Out-Of-Fold low-FPR Platt calibration on 1,200 real YouTube vs Modern AI clips
   (centers `0.50` probability boundary at the <= 10% FPR operating point so real family voice
   messages do not suffer high false-alarm rates; synchronized with `benchmarks/audio_calibration_oof.json`).
"""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly, welch

from backend.paths import MODELS_DIR
from backend.risk_scale import prob_to_risk_level

DEFAULT_AUDIO_DIR = MODELS_DIR / "audio_deepfake"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -40.0, 40.0))
    return 1.0 / (1.0 + float(np.exp(-x)))


# Synchronized with Strict 5-Fold Stratified OOF Low-FPR calibration on 1,200 clips
# (`benchmarks/audio_calibration_oof.json` & `benchmarks/stress_audio_1200.json`:
#  84.42% OOF Accuracy, 89.48% Precision, 78.00% Recall, 9.17% FPR, ROC-AUC 0.9000).
# Note: Empirical evaluation on `ai8shiro/deepfake-audio-wav2vec2-ONNX` established `logit[0] = spoof/fake`
# and `logit[1] = bonafide/real` (upstream config.json id2label is inverted relative to exported head weights).
AUDIO_PLATT_SLOPE = 3.3072
AUDIO_PLATT_INTERCEPT = -8.2136


class AudioDeepfakeEngine:
    """Runs Wav2Vec2-base FP16 ONNX anti-spoofing classifier + acoustic vocoder forensics."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_AUDIO_DIR,
        onnx_filename: str = "model_fp16.onnx",
        prefer_gpu: bool = True,
    ):
        self.model_dir = model_dir
        candidates = [model_dir / name for name in dict.fromkeys([onnx_filename, "model_fp16.onnx", "model.onnx"])]
        valid = [p for p in candidates if p.exists() and p.stat().st_size >= 1024]
        if not valid:
            raise FileNotFoundError(f"Audio ONNX model not found in {model_dir} (requested {onnx_filename})")
        self.model_path = valid[0]

        self.file_size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 2)
        with open(model_dir / "config.json", "r", encoding="utf-8") as fh:
            self.config = json.load(fh)
        with open(model_dir / "preprocessor_config.json", "r", encoding="utf-8") as fh:
            self.preproc = json.load(fh)

        self.target_sr = int(self.preproc.get("sampling_rate", 16000))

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
            "platt_slope": AUDIO_PLATT_SLOPE,
            "platt_intercept": AUDIO_PLATT_INTERCEPT,
        }

    def _transcode_via_ffmpeg(self, audio_bytes: bytes) -> tuple[np.ndarray, int]:
        """Decode AAC / M4A / MP3 / AMR / WebM audio containers via bundled ffmpeg."""
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.NamedTemporaryFile(suffix=".audio_in", delete=False) as f_in:
            f_in.write(audio_bytes)
            in_path = Path(f_in.name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_out:
            out_path = Path(f_out.name)

        try:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i", str(in_path),
                "-vn",
                "-ac", "1",
                "-ar", str(self.target_sr),
                "-f", "wav",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW, timeout=25)
            if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size < 128:
                err_tail = proc.stderr.decode("utf-8", errors="ignore")[-200:]
                raise ValueError(f"無法解碼音訊格式 (ffmpeg code={proc.returncode}): {err_tail}")
            data, sr = sf.read(str(out_path), dtype="float32", always_2d=True)
            return data, sr
        finally:
            in_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)

    def _load_and_resample(self, audio_bytes: bytes) -> tuple[np.ndarray, int, float, str]:
        decoder = "soundfile"
        try:
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        except Exception:
            data, sr = self._transcode_via_ffmpeg(audio_bytes)
            decoder = "ffmpeg_aac_m4a"

        mono = np.mean(data, axis=1).astype(np.float32)
        duration_sec = round(len(mono) / float(max(1, sr)), 2)

        if sr != self.target_sr and len(mono) > 0:
            gcd = math.gcd(sr, self.target_sr)
            mono = resample_poly(mono, self.target_sr // gcd, sr // gcd).astype(np.float32)
        return mono, sr, duration_sec, decoder

    @staticmethod
    def _acoustic_forensics(waveform: np.ndarray, sr: int) -> dict:
        """Compute interpretable spectral indicators of AI neural vocoders."""
        if len(waveform) < 512:
            return {"rms_db": -60.0, "spectral_flatness": 0.0, "high_freq_ratio_gt4khz": 0.0}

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
        return prob_to_risk_level(score)

    def _select_timeline_chunks(
        self,
        waveform: np.ndarray,
        max_chunks: int,
        chunk_sec: float,
    ) -> tuple[list[tuple[int, np.ndarray]], str]:
        """Slice short clips sequentially, or uniformly sample across the full timeline for long calls."""
        min_len = self.target_sr
        if len(waveform) < min_len:
            waveform = np.pad(waveform, (0, min_len - len(waveform)))

        chunk_len = int(self.target_sr * chunk_sec)
        if len(waveform) <= chunk_len * max_chunks:
            selected: list[tuple[int, np.ndarray]] = []
            for start in range(0, len(waveform), chunk_len):
                seg = waveform[start : start + chunk_len]
                if len(seg) < min_len and selected:
                    break
                if len(seg) < min_len:
                    seg = np.pad(seg, (0, min_len - len(seg)))
                selected.append((start, seg))
                if len(selected) >= max_chunks:
                    break
            return selected, "full_coverage"

        # Long recording (> max_chunks * chunk_sec): sample evenly across beginning, middle, and end
        starts = np.linspace(0, max(0, len(waveform) - chunk_len), max_chunks, dtype=int).tolist()
        selected = [(int(st), waveform[int(st) : int(st) + chunk_len]) for st in starts]
        return selected, "uniform_timeline_sample"

    def analyze_audio_bytes(self, audio_bytes: bytes, max_chunks: int = 4, chunk_sec: float = 5.0) -> dict:
        t0 = time.perf_counter()
        waveform, orig_sr, duration_sec, decoder = self._load_and_resample(audio_bytes)
        selected_chunks, sampling_mode = self._select_timeline_chunks(waveform, max_chunks=max_chunks, chunk_sec=chunk_sec)

        chunk_scores: list[dict] = []
        raw_diffs: list[float] = []
        sampled_samples = 0
        acoustic_parts: list[np.ndarray] = []

        for idx, (start_sample, seg) in enumerate(selected_chunks):
            sampled_samples += len(seg)
            acoustic_parts.append(seg)
            inp = self._normalize_chunk(seg)
            t_inf = time.perf_counter()
            logits = np.asarray(self.session.run(None, {self.input_name: inp})[0], dtype=np.float32).reshape(-1)
            inf_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
            logit_diff = float(logits[0] - logits[1]) if logits.size >= 2 else float(logits[0])
            raw_diffs.append(logit_diff)
            fake_p = round(_sigmoid(AUDIO_PLATT_SLOPE * logit_diff + AUDIO_PLATT_INTERCEPT), 4)
            start_sec = round(start_sample / float(self.target_sr), 1)
            end_sec = round(min(duration_sec, start_sec + len(seg) / float(self.target_sr)), 1)
            chunk_scores.append(
                {
                    "chunk_index": idx,
                    "start_sec": start_sec,
                    "end_sec": max(start_sec, end_sec),
                    "logit_diff": round(logit_diff, 4),
                    "fake_prob": fake_p,
                    "latency_ms": inf_ms,
                }
            )

        # Balanced mean+max fusion (avoids single-chunk background noise spikes triggering false positives)
        fused_diff = 0.50 * float(np.mean(raw_diffs)) + 0.50 * float(max(raw_diffs))
        overall_fake = round(_sigmoid(AUDIO_PLATT_SLOPE * fused_diff + AUDIO_PLATT_INTERCEPT), 4)
        cat_wave = np.concatenate(acoustic_parts) if acoustic_parts else waveform
        acoustics = self._acoustic_forensics(cat_wave, self.target_sr)
        analyzed_sec = round(min(duration_sec, sampled_samples / float(self.target_sr)), 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "overall_fake_prob": overall_fake,
            "fused_logit_diff": round(fused_diff, 4),
            "risk_score_100": round(overall_fake * 100.0, 1),
            "risk_level": self._risk_level(overall_fake),
            "original_sample_rate": orig_sr,
            "decoder": decoder,
            "duration_sec": duration_sec,
            "analyzed_duration_sec": analyzed_sec,
            "sampling_mode": sampling_mode,
            "chunks_analyzed": len(chunk_scores),
            "chunk_results": chunk_scores,
            "acoustic_forensics": acoustics,
            "provider": self.active_provider,
            "total_latency_ms": total_ms,
        }
