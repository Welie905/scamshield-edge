"""Real open-source lightweight ONNX Deepfake detection engine + Original v2.0 Meta-Fusion ONNX.

Key v2.0 Architecture Highlights (RTX 3050 4GB DirectML FP16, Zero Extra VRAM Bloat):
1. OpenCV YuNet (0.22 MB) detects faces + 5 landmarks and crops facial regions.
2. Face Specialist: `Deep-Fake-Detector-v2` FP16 (163.8 MB, calibrated fake_index=0) with
   Zero-Extra-VRAM 3-View Test-Time Augmentation (orig + hflip + center-85% crop).
3. Scene Forensics: `CommunityForensics ViT-Small` FP16 (68.8 MB, CVPR 2025).
4. Original 24-dim Digital Signal & Noise Forensics (FFT multi-band + azimuthal anisotropy,
   multi-scale ELA, SRM high-pass residuals, YCbCr chroma noise, RGB CFA correlations, JPEG blocks).
5. Self-Trained `scamshield_meta_fusion.onnx` (~3 KB MLP on CPU, 0.03 ms): fuses the 4 neural
   signals + 24 digital forensics features into a calibrated facial Deepfake probability.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from backend.face_detector import YuNetFaceDetector, build_forensic_overlay_b64
from backend.forensic_features import extract_forensic_features
from backend.paths import MODELS_DIR
from backend.risk_scale import prob_to_risk_level

RESAMPLE_MAP = {
    0: Image.Resampling.NEAREST,
    2: Image.Resampling.BILINEAR,
    3: Image.Resampling.BICUBIC,
}


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -40.0, 40.0))
    return 1.0 / (1.0 + float(np.exp(-x)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _center_crop_85(img: Image.Image) -> Image.Image:
    w, h = img.size
    dx, dy = int(w * 0.075), int(h * 0.075)
    return img.crop((dx, dy, max(dx + 1, w - dx), max(dy + 1, h - dy)))


def _resolve_onnx_candidates(model_dir: Path, requested: str, prefer_gpu: bool) -> list[Path]:
    """Return ordered existing valid ONNX model files, avoiding ConvInteger INT8 on pure CPU."""
    if not prefer_gpu and "int8" in requested.lower():
        order = ["model_fp16.onnx", "model.onnx", requested]
    elif prefer_gpu:
        order = [requested, "model_fp16.onnx", "model_int8.onnx", "model.onnx"]
    else:
        order = [requested, "model_fp16.onnx", "model.onnx"]

    seen: set[str] = set()
    candidates: list[Path] = []
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        p = model_dir / name
        if p.exists() and p.stat().st_size >= 1024:
            candidates.append(p)
    return candidates


class OnnxForensicClassifier:
    """Config-driven ONNX Vision Transformer classifier supporting FP32, FP16, and INT8 with safe fallback."""

    def __init__(
        self,
        model_dir: Path,
        onnx_filename: str,
        prefer_gpu: bool = True,
        model_tag: str = "",
        fake_index_override: int | None = None,
    ):
        self.model_dir = model_dir
        available = ort.get_available_providers()
        use_dml = prefer_gpu and ("DmlExecutionProvider" in available)
        candidates = _resolve_onnx_candidates(model_dir, onnx_filename, prefer_gpu=use_dml)
        if not candidates:
            raise FileNotFoundError(f"ONNX model not found in {model_dir} (requested {onnx_filename})")

        with open(model_dir / "config.json", "r", encoding="utf-8") as fh:
            self.config = json.load(fh)
        with open(model_dir / "preprocessor_config.json", "r", encoding="utf-8") as fh:
            self.preproc = json.load(fh)

        self.session = None
        self.model_path = candidates[0]
        last_err: Exception | None = None

        # 1. Try primary hardware provider (DirectML GPU or CPU)
        if use_dml:
            for cand in candidates:
                try:
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    self.session = ort.InferenceSession(
                        str(cand),
                        sess_options=opts,
                        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                    )
                    self.model_path = cand
                    break
                except Exception as exc:
                    last_err = exc

        # 2. Safe CPU fallback across CPU-compatible ONNX variants (FP16 / FP32)
        if self.session is None:
            cpu_candidates = _resolve_onnx_candidates(model_dir, onnx_filename, prefer_gpu=False)
            for cand in cpu_candidates:
                for opt_lvl in (
                    ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                    ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                ):
                    try:
                        opts = ort.SessionOptions()
                        opts.graph_optimization_level = opt_lvl
                        self.session = ort.InferenceSession(
                            str(cand),
                            sess_options=opts,
                            providers=["CPUExecutionProvider"],
                        )
                        self.model_path = cand
                        break
                    except Exception as exc:
                        last_err = exc
                if self.session is not None:
                    break

        if self.session is None:
            raise RuntimeError(f"Failed to initialize ONNX session in {model_dir}: {last_err}")

        actual_name = self.model_path.name
        if model_tag and onnx_filename in model_tag and actual_name != onnx_filename:
            self.model_tag = model_tag.replace(onnx_filename, actual_name)
        else:
            self.model_tag = model_tag or f"{model_dir.name}/{actual_name}"
        self.file_size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 2)
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32

        size_cfg = self.preproc.get("size", {"height": 224, "width": 224})
        self.resize_h = int(size_cfg.get("height", 224))
        self.resize_w = int(size_cfg.get("width", 224))
        self.crop_size = self.preproc.get("crop_size")
        self.resample = RESAMPLE_MAP.get(int(self.preproc.get("resample", 2)), Image.Resampling.BILINEAR)
        self.mean = np.array(self.preproc.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(self.preproc.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)

        if fake_index_override is not None:
            self.fake_index = int(fake_index_override)
        else:
            self.fake_index = 1
            id2label = self.config.get("id2label", {})
            for k, v in id2label.items():
                if any(tok in str(v).lower() for tok in ("fake", "ai", "synthetic", "manipulated")):
                    self.fake_index = int(k)
                    break

        final_h = int(self.crop_size) if self.crop_size else self.resize_h
        final_w = int(self.crop_size) if self.crop_size else self.resize_w
        dummy = np.zeros((1, 3, final_h, final_w), dtype=self.input_dtype)
        self.session.run(None, {self.input_name: dummy})

    def preprocess(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")
        if self.crop_size:
            target_short = min(self.resize_w, self.resize_h)
            w, h = rgb.size
            scale = target_short / float(min(w, h))
            new_w = max(int(self.crop_size), int(round(w * scale)))
            new_h = max(int(self.crop_size), int(round(h * scale)))
            rgb = rgb.resize((new_w, new_h), self.resample)

            cs = int(self.crop_size)
            left = max(0, (rgb.width - cs) // 2)
            top = max(0, (rgb.height - cs) // 2)
            rgb = rgb.crop((left, top, left + cs, top + cs))
        elif rgb.size != (self.resize_w, self.resize_h):
            rgb = rgb.resize((self.resize_w, self.resize_h), self.resample)

        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        arr = (arr - self.mean) / self.std
        batch = np.expand_dims(arr, axis=0)
        return np.ascontiguousarray(batch, dtype=self.input_dtype)

    def predict_logits(self, image: Image.Image) -> tuple[np.ndarray, float]:
        tensor = self.preprocess(image)
        t0 = time.perf_counter()
        logits = np.asarray(self.session.run(None, {self.input_name: tensor})[0], dtype=np.float32).reshape(-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return logits, latency_ms

    def predict(self, image: Image.Image) -> dict:
        logits, latency_ms = self.predict_logits(image)
        if logits.size == 1:
            fake_prob = _sigmoid(float(logits[0]))
            real_prob = 1.0 - fake_prob
        else:
            probs = _softmax(logits)
            fake_prob = float(probs[self.fake_index])
            real_prob = float(1.0 - fake_prob)

        return {
            "model": self.model_tag,
            "provider": self.active_provider,
            "fake_prob": round(fake_prob, 4),
            "real_prob": round(real_prob, 4),
            "latency_ms": round(latency_ms, 2),
        }


class DualDeepfakeEngine:
    """v2.0 Edge AI Forensics Engine with Original 28-dim Forensic Meta-Fusion ONNX."""

    def __init__(
        self,
        face_variant: str = "model_fp16.onnx",
        scene_variant: str = "model_fp16.onnx",
        prefer_gpu: bool = True,
        enable_meta_fusion: bool = True,
    ):
        self.face_detector = YuNetFaceDetector()
        self.face_specialist = OnnxForensicClassifier(
            MODELS_DIR / "deepfake_v2",
            face_variant,
            prefer_gpu=prefer_gpu,
            model_tag=f"DeepFakeDetector-v2 ({face_variant})",
            fake_index_override=0,
        )
        self.scene_forensics = OnnxForensicClassifier(
            MODELS_DIR / "community_forensics",
            scene_variant,
            prefer_gpu=prefer_gpu,
            model_tag=f"CommunityForensics-ViT-Small ({scene_variant})",
        )

        # Load self-trained lightweight Meta-Fusion ONNX (~3 KB, runs on CPU in ~0.03 ms, 0 MB extra VRAM)
        self.meta_fusion_path = MODELS_DIR / "scamshield_meta_fusion.onnx"
        self.meta_fusion_session = None
        if enable_meta_fusion and self.meta_fusion_path.exists():
            try:
                sess = ort.InferenceSession(str(self.meta_fusion_path), providers=["CPUExecutionProvider"])
                if sess.get_inputs()[0].shape[1] == 28:
                    self.meta_fusion_session = sess
            except Exception:
                self.meta_fusion_session = None

    @staticmethod
    def _risk_level(score: float) -> str:
        return prob_to_risk_level(score)

    def metadata(self) -> dict:
        return {
            "face_detector": {
                "name": "OpenCV YuNet (2023mar)",
                "size_mb": round(self.face_detector.model_path.stat().st_size / (1024 * 1024), 2),
            },
            "face_specialist": {
                "name": self.face_specialist.model_tag,
                "source": "onnx-community/Deep-Fake-Detector-v2-Model-ONNX",
                "provider": self.face_specialist.active_provider,
                "size_mb": self.face_specialist.file_size_mb,
                "calibrated_fake_index": self.face_specialist.fake_index,
            },
            "scene_forensics": {
                "name": self.scene_forensics.model_tag,
                "source": "onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX",
                "provider": self.scene_forensics.active_provider,
                "size_mb": self.scene_forensics.file_size_mb,
            },
            "meta_fusion_onnx": {
                "enabled": self.meta_fusion_session is not None,
                "name": "ScamShield-Forensic-MetaFusion-MLP-v2 (28-dim)",
                "size_bytes": self.meta_fusion_path.stat().st_size if self.meta_fusion_path.exists() else 0,
            },
        }

    def predict_face_meta(self, face_img: Image.Image) -> dict:
        """Run 3-view Zero-VRAM TTA + CVPR2025 ViT + 24-dim Digital Forensics -> Meta-Fusion ONNX."""
        rgb = face_img.convert("RGB")
        lg_orig, ms1 = self.face_specialist.predict_logits(rgb)
        lg_flip, ms2 = self.face_specialist.predict_logits(ImageOps.mirror(rgb))
        lg_crop, ms3 = self.face_specialist.predict_logits(_center_crop_85(rgb))
        lg_cf, ms_cf = self.scene_forensics.predict_logits(rgb)

        f24 = extract_forensic_features(rgb)
        l_orig = float(lg_orig[0] - lg_orig[1])
        l_flip = float(lg_flip[0] - lg_flip[1])
        l_crop = float(lg_crop[0] - lg_crop[1])
        l_cf = float(lg_cf[0])

        vec = np.concatenate([np.array([l_orig, l_flip, l_crop, l_cf], dtype=np.float32), f24]).reshape(1, 28)
        meta_prob = float(self.meta_fusion_session.run(None, {"features": vec})[0][0, 0])

        orig_probs = _softmax(lg_orig)
        cf_prob = _sigmoid(l_cf)
        return {
            "meta_fake_prob": round(meta_prob, 4),
            "face_specialist_fake_prob": round(float(orig_probs[self.face_specialist.fake_index]), 4),
            "scene_forensics_fake_prob": round(cf_prob, 4),
            "face_specialist_latency_ms": round(ms1 + ms2 + ms3, 2),
            "scene_forensics_latency_ms": round(ms_cf, 2),
        }

    def analyze_live_frame(self, image: Image.Image) -> dict:
        """Real-time frame inspection (~70-100 ms) using Expression-Hardened Meta-Fusion ONNX + motion-blur guard."""
        t0 = time.perf_counter()
        image = ImageOps.exif_transpose(image)
        faces = self.face_detector.detect(image)
        out_faces: list[dict] = []
        for idx, face in enumerate(faces):
            crop = face.crop
            crop_gray = cv2.cvtColor(np.asarray(crop.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_32F).var())
            is_blurred = sharpness < 38.0
            face_area_ratio = (face.bbox[2] * face.bbox[3]) / float(max(1, image.width * image.height))
            target_crop = image if (face_area_ratio >= 0.18 or max(image.width, image.height) <= 320) else crop

            if self.meta_fusion_session is not None:
                mf = self.predict_face_meta(target_crop)
                raw_fp = float(mf["meta_fake_prob"])
            else:
                res = self.face_specialist.predict(_center_crop_85(target_crop) if min(target_crop.width, target_crop.height) >= 120 else target_crop)
                raw_fp = float(res["fake_prob"])

            fp = raw_fp * 0.72 if (is_blurred and raw_fp < 0.88) else raw_fp
            out_faces.append(
                {
                    "face_id": idx + 1,
                    "bbox": face.bbox,
                    "confidence": face.confidence,
                    "raw_fake_prob": round(raw_fp, 4),
                    "fake_prob": round(fp, 4),
                    "sharpness": round(sharpness, 1),
                    "is_motion_blurred": is_blurred,
                    "meta_fusion_used": self.meta_fusion_session is not None,
                    "risk_level": self._risk_level(fp),
                }
            )
        max_prob = max((f["fake_prob"] for f in out_faces), default=0.0)
        return {
            "image_width": image.width,
            "image_height": image.height,
            "faces": out_faces,
            "max_fake_prob": round(max_prob, 4),
            "risk_level": self._risk_level(max_prob),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def analyze_image(self, image: Image.Image, include_overlay: bool = True) -> dict:
        t_total = time.perf_counter()
        image = ImageOps.exif_transpose(image)
        min_side = min(image.width, image.height)
        is_high_res = min_side >= 384

        # 1. Face detection
        t_det = time.perf_counter()
        faces = self.face_detector.detect(image)
        det_ms = round((time.perf_counter() - t_det) * 1000.0, 2)

        # 2. Full-frame baseline (only needed if no faces or high-res scene context)
        full_face_spec = self.face_specialist.predict(image) if (not faces or not self.meta_fusion_session) else None
        full_scene = self.scene_forensics.predict(image) if is_high_res else None

        # 3. Per-face evaluation with v2.0 Original 28-dim Meta-Fusion ONNX (when available)
        face_reports: list[dict] = []
        for idx, face in enumerate(faces):
            crop_min = min(face.crop.width, face.crop.height)
            face_area_ratio = (face.bbox[2] * face.bbox[3]) / float(max(1, image.width * image.height))
            target_crop = image if (face_area_ratio >= 0.18 or max(image.width, image.height) <= 320) else face.crop

            if self.meta_fusion_session is not None:
                mf = self.predict_face_meta(target_crop)
                fused = mf["meta_fake_prob"]
                f_prob = mf["face_specialist_fake_prob"]
                scene_prob = mf["scene_forensics_fake_prob"]
                f_ms = mf["face_specialist_latency_ms"]
                scene_ms = mf["scene_forensics_latency_ms"]
                disagreement = round(abs(f_prob - scene_prob), 4) if is_high_res else 0.0
                meta_used = True
            else:
                f_spec = self.face_specialist.predict(target_crop)
                f_prob = f_spec["fake_prob"]
                f_ms = f_spec["latency_ms"]
                if crop_min >= 384:
                    s_res = self.scene_forensics.predict(target_crop)
                    fused = round(f_prob * 0.65 + s_res["fake_prob"] * 0.35, 4)
                    scene_prob = s_res["fake_prob"]
                    scene_ms = s_res["latency_ms"]
                    disagreement = round(abs(f_prob - s_res["fake_prob"]), 4)
                else:
                    fused = f_prob
                    scene_prob = None
                    scene_ms = 0.0
                    disagreement = 0.0
                meta_used = False

            face_reports.append(
                {
                    "face_id": idx + 1,
                    "bbox": face.bbox,
                    "detection_confidence": face.confidence,
                    "landmarks": face.landmarks,
                    "face_specialist_fake_prob": f_prob,
                    "scene_forensics_fake_prob": scene_prob,
                    "fused_fake_prob": fused,
                    "meta_fusion_used": meta_used,
                    "risk_level": self._risk_level(fused),
                    "model_disagreement": disagreement,
                    "needs_agent_review": disagreement >= 0.35 or fused >= 0.35,
                    "face_specialist_latency_ms": f_ms,
                    "scene_forensics_latency_ms": scene_ms,
                }
            )

        # 4. Aggregate overall vision risk score
        if face_reports:
            max_face_risk = max(f["fused_fake_prob"] for f in face_reports)
            if full_scene is not None:
                overall_fake_prob = round(max(max_face_risk, full_scene["fake_prob"] * 0.80), 4)
            else:
                overall_fake_prob = round(max_face_risk, 4)
        else:
            if full_scene is not None and full_face_spec is not None:
                overall_fake_prob = round(
                    full_scene["fake_prob"] * 0.60 + full_face_spec["fake_prob"] * 0.40, 4
                )
            elif full_face_spec is not None:
                overall_fake_prob = full_face_spec["fake_prob"]
            else:
                overall_fake_prob = 0.0

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        overlay_b64 = build_forensic_overlay_b64(image, face_reports) if include_overlay else None

        res_mode = "v2_meta_fusion_28d" if (face_reports and self.meta_fusion_session) else (
            "high_res_dual_fusion" if is_high_res else "face_specialist_fast"
        )
        return {
            "overall_fake_prob": overall_fake_prob,
            "risk_score_100": round(overall_fake_prob * 100.0, 1),
            "risk_level": self._risk_level(overall_fake_prob),
            "resolution_mode": res_mode,
            "meta_fusion_active": self.meta_fusion_session is not None,
            "faces_detected": len(face_reports),
            "face_detection_ms": det_ms,
            "full_frame_face_specialist": full_face_spec,
            "full_frame_scene_forensics": full_scene,
            "faces": face_reports,
            "total_latency_ms": total_ms,
            "forensic_overlay_png_b64": overlay_b64,
        }
