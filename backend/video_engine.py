"""v2.4 Video Audio-Visual Dual-Track Deepfake Forensics & Face-Region Temporal Stability Detector.

Supports .mp4 / .webm / .mov / .avi uploads:
1. Uniformly samples up to N keyframes via OpenCV and evaluates facial Deepfake probability per frame.
2. Measures true adjacent-frame (`f_idx` vs `f_idx + 1`) face-region sharpness & probability jitter
   on detected facial bounding boxes (rather than whole-frame background sharpness).
3. Extracts up to 25 seconds of audio via bundled `imageio-ffmpeg` and runs low-FPR calibrated
   Wav2Vec2 FP16 voice anti-spoofing as a corroborating auxiliary track.
4. Returns a synchronized Audio-Visual Forensic Report + peak-risk keyframe heatmap overlay.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from backend.audio_engine import AudioDeepfakeEngine
from backend.deepfake_engine import DualDeepfakeEngine
from backend.risk_scale import score_100_to_risk_level


def _face_region_sharpness(frame_bgr: np.ndarray, faces: list[dict]) -> float:
    """Compute Laplacian variance specifically on the primary detected face bbox (or center crop fallback)."""
    h, w = frame_bgr.shape[:2]
    if faces:
        bx, by, bw, bh = faces[0]["bbox"]
        x1 = max(0, min(w - 1, int(bx)))
        y1 = max(0, min(h - 1, int(by)))
        x2 = max(x1 + 1, min(w, int(bx + bw)))
        y2 = max(y1 + 1, min(h, int(by + bh)))
        roi = frame_bgr[y1:y2, x1:x2]
    else:
        dx, dy = w // 4, h // 4
        roi = frame_bgr[dy : max(dy + 1, h - dy), dx : max(dx + 1, w - dx)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


class VideoForensicsEngine:
    """Dual-track (.mp4 video frames + audio soundtrack) Edge AI Deepfake forensics."""

    def __init__(self, vision_engine: DualDeepfakeEngine, audio_engine: AudioDeepfakeEngine):
        self.vision_engine = vision_engine
        self.audio_engine = audio_engine
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    def _extract_audio_wav(self, video_path: Path) -> bytes | None:
        """Extract up to 25 seconds of 16 kHz mono WAV audio track from video via bundled ffmpeg."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            cmd = [
                self.ffmpeg_exe,
                "-y",
                "-i", str(video_path),
                "-vn",
                "-t", "25",
                "-ac", "1",
                "-ar", "16000",
                "-f", "wav",
                str(wav_path),
            ]
            no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            proc = subprocess.run(cmd, capture_output=True, creationflags=no_win, timeout=25)
            if proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1024:
                return wav_path.read_bytes()
            return None
        except Exception:
            return None
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass

    @staticmethod
    def _risk_level(score_100: float) -> str:
        return score_100_to_risk_level(score_100)

    def analyze_video_bytes(
        self,
        video_bytes: bytes,
        filename: str = "upload.mp4",
        max_frames: int = 10,
    ) -> dict:
        t0 = time.perf_counter()
        suffix = Path(filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(video_bytes)
            video_path = Path(tmp.name)

        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise ValueError("無法開啟此影片檔案，請確認格式為標準 MP4 / WEBM / MOV / AVI。")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_sec = round(total_frames / max(fps, 1.0), 2) if total_frames > 0 else 0.0

            if total_frames > 0:
                indices = sorted(set(np.linspace(0, max(0, total_frames - 1), min(max_frames, total_frames), dtype=int).tolist()))
            else:
                indices = list(range(0, max_frames * 15, 15))

            timeline: list[dict] = []
            peak_img: Image.Image | None = None
            peak_prob = -1.0
            face_sharpness_vals: list[float] = []
            adjacent_prob_deltas: list[float] = []
            adjacent_sharp_ratios: list[float] = []
            neighbor_probes_done = 0

            for f_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(rgb)
                vres = self.vision_engine.analyze_image(pil_frame, include_overlay=False)
                # H.264/VP9 video codecs erase 8x8 JPEG-ELA block artifacts that still-image Meta-Fusion relies on;
                # blend codec-resilient neural face/scene probabilities so compressed video swaps are not suppressed.
                faces = vres.get("faces", [])
                if faces:
                    f_prob = max(
                        max(
                            float(f["fused_fake_prob"]),
                            0.78 * float(f["face_specialist_fake_prob"])
                            + 0.22 * float(f["scene_forensics_fake_prob"] if f["scene_forensics_fake_prob"] is not None else f["face_specialist_fake_prob"]),
                        )
                        for f in faces
                    )
                else:
                    f_prob = float(vres["overall_fake_prob"])

                # Face-ROI sharpness (instead of whole-frame background Laplacian)
                sharp = _face_region_sharpness(frame_bgr, vres.get("faces", []))
                face_sharpness_vals.append(sharp)

                # Probe immediate consecutive neighbor frame (`f_idx + 1`) up to 3 times when a face is present
                # to measure true short-window frame-to-frame face-swap flicker (~33-40 ms apart)
                if vres["faces_detected"] > 0 and neighbor_probes_done < 3 and (total_frames == 0 or f_idx + 1 < total_frames):
                    ok_next, next_bgr = cap.read()
                    if ok_next and next_bgr is not None:
                        neighbor_probes_done += 1
                        next_pil = Image.fromarray(cv2.cvtColor(next_bgr, cv2.COLOR_BGR2RGB))
                        next_res = self.vision_engine.analyze_live_frame(next_pil)
                        next_prob = float(next_res["max_fake_prob"]) if next_res["faces"] else f_prob
                        next_sharp = _face_region_sharpness(next_bgr, next_res.get("faces", []))
                        adjacent_prob_deltas.append(abs(f_prob - next_prob))
                        adjacent_sharp_ratios.append(abs(sharp - next_sharp) / (max(sharp, next_sharp) + 1e-5))

                sec = round(f_idx / max(fps, 1.0), 2)
                timeline.append(
                    {
                        "frame_index": int(f_idx),
                        "timestamp_sec": sec,
                        "fake_prob": round(f_prob, 4),
                        "risk_score_100": round(f_prob * 100.0, 1),
                        "faces_detected": vres["faces_detected"],
                        "face_sharpness": round(sharp, 1),
                    }
                )
                if f_prob > peak_prob:
                    peak_prob = f_prob
                    peak_img = pil_frame

            cap.release()
            if not timeline:
                raise ValueError("影片中無法解碼有效影像幀。")

            peak_overlay_b64 = None
            if peak_img is not None:
                peak_full = self.vision_engine.analyze_image(peak_img, include_overlay=True)
                peak_overlay_b64 = peak_full.get("forensic_overlay_png_b64")

            probs = np.array([t["fake_prob"] for t in timeline], dtype=np.float64)
            mean_prob = float(np.mean(probs))
            max_prob = float(np.max(probs))

            # Combine true consecutive-frame face jitter with keyframe face-sharpness stability
            adj_p_jitter = float(np.mean(adjacent_prob_deltas)) if adjacent_prob_deltas else 0.0
            adj_s_jitter = float(np.mean(adjacent_sharp_ratios)) if adjacent_sharp_ratios else 0.0
            if len(probs) >= 3:
                kf_jitter = float(np.mean(np.abs(np.diff(probs))))
                sharp_arr = np.array(face_sharpness_vals, dtype=np.float64)
                sharp_cv = float(np.std(sharp_arr) / (np.mean(sharp_arr) + 1e-5))
                flicker_score = round(
                    min(
                        1.0,
                        adj_p_jitter * 2.2
                        + adj_s_jitter * 0.8
                        + kf_jitter * 1.2
                        + max(0.0, sharp_cv - 0.40) * 0.35,
                    ),
                    4,
                )
            else:
                flicker_score = round(min(1.0, adj_p_jitter * 2.2 + adj_s_jitter * 0.8), 4)

            visual_video_prob = min(0.99, 0.55 * max_prob + 0.45 * mean_prob + (0.05 if flicker_score >= 0.35 else 0.0))
            visual_risk_100 = round(visual_video_prob * 100.0, 1)

            wav_bytes = self._extract_audio_wav(video_path)
            audio_res = None
            audio_risk_100 = None
            if wav_bytes:
                try:
                    audio_res = self.audio_engine.analyze_audio_bytes(wav_bytes, max_chunks=4, chunk_sec=5.0)
                    audio_risk_100 = audio_res["risk_score_100"]
                except Exception:
                    audio_res = None

            # Audio-Visual Fusion (conservative auxiliary weight on audio when visual is clean)
            p_v = visual_risk_100 / 100.0
            p_a = (audio_risk_100 / 100.0) if audio_risk_100 is not None else 0.0
            aud_w = 0.85 if p_v >= 0.40 else 0.58
            fused_prob = 1.0 - (1.0 - 0.94 * p_v) * (1.0 - aud_w * p_a if audio_risk_100 is not None else 1.0)
            if p_v >= 0.50 and p_a >= 0.50:
                fused_prob = min(0.99, fused_prob + 0.08)
            overall_score_100 = round(fused_prob * 100.0, 1)

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "filename": filename,
                "duration_sec": duration_sec,
                "fps": round(fps, 1),
                "frames_analyzed": len(timeline),
                "adjacent_pairs_probed": neighbor_probes_done,
                "has_audio_track": audio_res is not None,
                "visual_risk_100": visual_risk_100,
                "audio_risk_100": audio_risk_100,
                "temporal_flicker_score": flicker_score,
                "overall_risk_score_100": overall_score_100,
                "risk_level": self._risk_level(overall_score_100),
                "frame_timeline": timeline,
                "peak_frame_overlay_png_b64": peak_overlay_b64,
                "audio_analysis": audio_res,
                "total_latency_ms": total_ms,
            }
        finally:
            try:
                video_path.unlink(missing_ok=True)
            except Exception:
                pass
