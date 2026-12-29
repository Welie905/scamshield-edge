"""Lightweight OpenCV YuNet face detection (0.22 MB ONNX) and forensic heatmap visualization."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_YUNET_PATH = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"


@dataclass
class DetectedFace:
    bbox: list[int]  # [x, y, w, h]
    confidence: float
    landmarks: dict[str, list[int]]
    crop: Image.Image


class YuNetFaceDetector:
    """Fast 220 KB ONNX face detector using OpenCV FaceDetectorYN."""

    def __init__(
        self,
        model_path: Path = DEFAULT_YUNET_PATH,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        max_side: int = 1280,
    ):
        if not model_path.exists():
            raise FileNotFoundError(f"YuNet model not found: {model_path}")
        self.model_path = model_path
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_side = max_side
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            5000,
        )

    def detect(self, image: Image.Image, margin: float = 0.35, max_faces: int = 4) -> list[DetectedFace]:
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        bgr_full = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

        scale = 1.0
        if max(orig_w, orig_h) > self.max_side:
            scale = self.max_side / float(max(orig_w, orig_h))
            det_w = max(1, int(round(orig_w * scale)))
            det_h = max(1, int(round(orig_h * scale)))
            bgr_det = cv2.resize(bgr_full, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = orig_w, orig_h
            bgr_det = bgr_full

        self.detector.setInputSize((det_w, det_h))
        _, raw_faces = self.detector.detect(bgr_det)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        # Sort by area * confidence descending so primary speakers come first
        raw_faces = sorted(raw_faces, key=lambda f: float(f[2] * f[3] * f[14]), reverse=True)[:max_faces]

        results: list[DetectedFace] = []
        inv = 1.0 / scale
        for row in raw_faces:
            x, y, w, h = [int(round(float(v) * inv)) for v in row[:4]]
            x = max(0, min(x, orig_w - 1))
            y = max(0, min(y, orig_h - 1))
            w = max(1, min(w, orig_w - x))
            h = max(1, min(h, orig_h - y))
            conf = round(float(row[14]), 4)

            landmarks = {
                "right_eye": [int(round(float(row[4]) * inv)), int(round(float(row[5]) * inv))],
                "left_eye": [int(round(float(row[6]) * inv)), int(round(float(row[7]) * inv))],
                "nose": [int(round(float(row[8]) * inv)), int(round(float(row[9]) * inv))],
                "mouth_right": [int(round(float(row[10]) * inv)), int(round(float(row[11]) * inv))],
                "mouth_left": [int(round(float(row[12]) * inv)), int(round(float(row[13]) * inv))],
            }

            # Expand to a square-ish crop including jawline & hairline blending boundaries
            side = max(w, h)
            pad = int(round(side * margin))
            cx = x + w // 2
            cy = y + h // 2
            half = side // 2 + pad
            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x2 = min(orig_w, cx + half)
            y2 = min(orig_h, cy + half)
            crop = rgb.crop((x1, y1, x2, y2))

            results.append(DetectedFace(bbox=[x, y, w, h], confidence=conf, landmarks=landmarks, crop=crop))

        return results


def build_forensic_overlay_b64(
    image: Image.Image,
    face_results: list[dict],
    max_width: int = 720,
) -> str:
    """Create a base64 PNG combining high-frequency residual heatmap and risk bounding boxes."""
    rgb = image.convert("RGB")
    if rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        rgb = rgb.resize((max_width, max(1, int(round(rgb.height * ratio)))), Image.Resampling.BILINEAR)
    scale_x = rgb.width / float(image.width)
    scale_y = rgb.height / float(image.height)

    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

    # Error-Level / High-Pass Forensic Residual Map (highlights GAN/Diffusion blending seams)
    encode_ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if encode_ok:
        recomp = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        ela = cv2.absdiff(bgr, recomp).astype(np.float32)
        ela_gray = cv2.cvtColor(ela, cv2.COLOR_BGR2GRAY)
    else:
        ela_gray = np.zeros(bgr.shape[:2], dtype=np.float32)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    residual = cv2.GaussianBlur(ela_gray * 0.65 + lap * 0.35, (15, 15), 0)
    norm = cv2.normalize(residual, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    overlay = cv2.addWeighted(bgr, 0.72, heat, 0.28, 0)

    # Draw face bounding boxes & risk labels
    for idx, f in enumerate(face_results):
        bx, by, bw, bh = f["bbox"]
        x1 = int(round(bx * scale_x))
        y1 = int(round(by * scale_y))
        x2 = int(round((bx + bw) * scale_x))
        y2 = int(round((by + bh) * scale_y))
        score = f["fused_fake_prob"]
        if score >= 0.70:
            color = (40, 40, 240)  # Red (BGR)
        elif score >= 0.45:
            color = (0, 165, 255)  # Orange
        else:
            color = (80, 210, 80)  # Green
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = f"Face #{idx + 1}: {score * 100:.1f}% Fake"
        cv2.putText(
            overlay,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    out_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(out_rgb).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
