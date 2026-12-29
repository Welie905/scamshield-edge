"""Original 24-Dimensional Digital Signal & Noise Forensics Feature Extractor (Pure NumPy + OpenCV, ~5 ms).

Extracts physics- and camera-pipeline-level artifacts left by GAN, Diffusion, and Face-Swap generators:
 1-5.  2D FFT Multi-Band Radial Power Spectrum + Spectral Slope + Azimuthal Anisotropy
 6-10. Multi-Scale JPEG Error Level Analysis (ELA q=90 mean/std/p95, q=75 mean, center-vs-border ELA ratio)
11-13. SRM-Inspired High-Pass Noise Residuals (1st-order, 2nd-order, 3x3 edge-residual energy & kurtosis)
14-15. YCbCr Chrominance-to-Luminance High-Pass Noise Ratios (Cr/Y, Cb/Y)
16-18. RGB Cross-Channel CFA Demosaicing Noise Correlations (R-G, G-B, R-B)
19-20. Center-vs-Border Laplacian Sharpness Asymmetry + Local Noise Variance Heterogeneity (4x4 grid CV)
21-22. 8x8 JPEG Block Boundary Discontinuity Score (horizontal & vertical)
23-24. HSV Color Saturation & Value High-Pass Micro-Texture Ratios
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

FORENSIC_FEATURE_NAMES = [
    "fft_low_mid_ratio",
    "fft_mid_high_ratio",
    "fft_high_ratio",
    "fft_log_slope",
    "fft_azimuthal_anisotropy",
    "ela90_mean",
    "ela90_std",
    "ela90_p95",
    "ela75_mean",
    "ela_center_border_ratio",
    "srm_res1_std",
    "srm_res2_std",
    "srm_res3_kurtosis",
    "chroma_cr_noise_ratio",
    "chroma_cb_noise_ratio",
    "cfa_rg_noise_corr",
    "cfa_gb_noise_corr",
    "cfa_rb_noise_corr",
    "center_border_sharpness_ratio",
    "local_noise_grid_cv",
    "jpeg_block_discontinuity_h",
    "jpeg_block_discontinuity_v",
    "hsv_sat_std",
    "hsv_sat_hp_ratio",
]

# Classic Steganalysis Rich Model (SRM) high-pass residual kernels
_SRM_K1 = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32)
_SRM_K2 = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32) / 2.0
_SRM_K3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.ravel() - float(np.mean(a))
    b0 = b.ravel() - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0)) + 1e-6
    return float(np.dot(a0, b0) / denom)


def extract_forensic_features(image: Image.Image) -> np.ndarray:
    """Compute a 24-element float32 vector of digital signal forensics cues (~4-6 ms on CPU)."""
    rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr_u8 = np.asarray(rgb, dtype=np.uint8)
    bgr_u8 = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # 1-5. 2D FFT Multi-Band Radial Spectrum + Azimuthal Anisotropy
    f = np.fft.fftshift(np.fft.fft2(gray - float(np.mean(gray))))
    mag = np.log1p(np.abs(f))
    h, w = mag.shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = float(min(cy, cx))

    total_e = float(np.sum(mag)) + 1e-6
    b0 = float(np.sum(mag[(r >= 2) & (r < 0.20 * r_max)]))
    b1 = float(np.sum(mag[(r >= 0.20 * r_max) & (r < 0.45 * r_max)]))
    b2 = float(np.sum(mag[(r >= 0.45 * r_max) & (r < 0.72 * r_max)]))
    b3 = float(np.sum(mag[r >= 0.72 * r_max]))
    fft_low_mid = b1 / total_e
    fft_mid_high = b2 / total_e
    fft_high = b3 / total_e
    fft_slope = float(np.log((b3 + 1e-3) / (b0 + 1e-3)))

    # Azimuthal anisotropy: GAN upsampling creates cross-shaped axis spikes (0/90 deg vs 45 deg)
    ang = np.abs(np.arctan2(yy - cy, xx - cx))
    mid_ring = (r >= 0.25 * r_max) & (r < 0.85 * r_max)
    axis_mask = mid_ring & ((ang < 0.18) | (ang > np.pi - 0.18) | (np.abs(ang - np.pi / 2) < 0.18))
    diag_mask = mid_ring & (np.abs(ang - np.pi / 4) < 0.22) | (mid_ring & (np.abs(ang - 3 * np.pi / 4) < 0.22))
    axis_e = float(np.mean(mag[axis_mask])) if np.any(axis_mask) else 0.0
    diag_e = float(np.mean(mag[diag_mask])) if np.any(diag_mask) else 1e-5
    fft_aniso = float(axis_e / (diag_e + 1e-5))

    # 6-10. Multi-Scale JPEG Error Level Analysis (ELA q=90 & q=75 + Center/Border ratio)
    ok90, enc90 = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok90:
        re90 = cv2.imdecode(enc90, cv2.IMREAD_COLOR)
        ela90 = np.abs(bgr_u8.astype(np.float32) - re90.astype(np.float32))
        ela90_mean = float(np.mean(ela90)) / 255.0
        ela90_std = float(np.std(ela90)) / 255.0
        ela90_p95 = float(np.percentile(ela90, 95)) / 255.0
        ela_gray = np.mean(ela90, axis=2)
        c_ela = float(np.mean(ela_gray[64:192, 64:192])) + 1e-5
        mask_b = np.ones((256, 256), dtype=bool)
        mask_b[64:192, 64:192] = False
        b_ela = float(np.mean(ela_gray[mask_b])) + 1e-5
        ela_cb_ratio = float(np.clip(c_ela / b_ela, 0.1, 5.0))
    else:
        ela90_mean = ela90_std = ela90_p95 = 0.0
        ela_cb_ratio = 1.0

    ok75, enc75 = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if ok75:
        re75 = cv2.imdecode(enc75, cv2.IMREAD_COLOR)
        ela75_mean = float(np.mean(np.abs(bgr_u8.astype(np.float32) - re75.astype(np.float32)))) / 255.0
    else:
        ela75_mean = 0.0

    # 11-13. SRM High-Pass Noise Residuals
    r1 = cv2.filter2D(gray, cv2.CV_32F, _SRM_K1)
    r2 = cv2.filter2D(gray, cv2.CV_32F, _SRM_K2)
    r3 = cv2.filter2D(gray, cv2.CV_32F, _SRM_K3)
    srm1_std = float(np.std(r1))
    srm2_std = float(np.std(r2))
    r3_centered = r3 - float(np.mean(r3))
    r3_var = float(np.mean(r3_centered ** 2)) + 1e-8
    srm3_kurt = float(np.clip(np.mean(r3_centered ** 4) / (r3_var ** 2), 0.0, 50.0))

    # 14-15. YCbCr Chrominance vs Luminance High-Pass Noise Ratios
    ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y_hp = cv2.Laplacian(ycrcb[:, :, 0], cv2.CV_32F, ksize=3)
    cr_hp = cv2.Laplacian(ycrcb[:, :, 1], cv2.CV_32F, ksize=3)
    cb_hp = cv2.Laplacian(ycrcb[:, :, 2], cv2.CV_32F, ksize=3)
    y_std = float(np.std(y_hp)) + 1e-5
    cr_ratio = float(np.std(cr_hp)) / y_std
    cb_ratio = float(np.std(cb_hp)) / y_std

    # 16-18. RGB Cross-Channel CFA Demosaicing Noise Correlations
    r_hp = cv2.Laplacian(arr_u8[:, :, 0].astype(np.float32), cv2.CV_32F, ksize=3)
    g_hp = cv2.Laplacian(arr_u8[:, :, 1].astype(np.float32), cv2.CV_32F, ksize=3)
    b_hp = cv2.Laplacian(arr_u8[:, :, 2].astype(np.float32), cv2.CV_32F, ksize=3)
    rg_corr = _corr(r_hp, g_hp)
    gb_corr = _corr(g_hp, b_hp)
    rb_corr = _corr(r_hp, b_hp)

    # 19-20. Center-vs-Border Sharpness Asymmetry & 4x4 Local Noise Grid Heterogeneity
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    c_sharp = float(np.mean(lap_abs[64:192, 64:192])) + 1e-5
    mask_b2 = np.ones((256, 256), dtype=bool)
    mask_b2[64:192, 64:192] = False
    b_sharp = float(np.mean(lap_abs[mask_b2])) + 1e-5
    sharp_ratio = float(np.clip(c_sharp / b_sharp, 0.1, 10.0))

    grid_stds = [
        float(np.std(r3[gy : gy + 64, gx : gx + 64]))
        for gy in range(0, 256, 64)
        for gx in range(0, 256, 64)
    ]
    noise_grid_cv = float(np.std(grid_stds) / (np.mean(grid_stds) + 1e-6))

    # 21-22. 8x8 JPEG Block Boundary Discontinuity (measures real camera JPEG vs synthetic generation)
    diff_v = np.abs(gray[:, 1:] - gray[:, :-1])
    diff_h = np.abs(gray[1:, :] - gray[:-1, :])
    blk_v = float(np.mean(diff_v[:, 7::8])) / (float(np.mean(diff_v)) + 1e-6)
    blk_h = float(np.mean(diff_h[7::8, :])) / (float(np.mean(diff_h)) + 1e-6)

    # 23-24. HSV Saturation Micro-Texture
    hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    sat_std = float(np.std(hsv[:, :, 1]))
    sat_hp = float(np.std(cv2.Laplacian(hsv[:, :, 1], cv2.CV_32F, ksize=3)))
    val_hp = float(np.std(cv2.Laplacian(hsv[:, :, 2], cv2.CV_32F, ksize=3))) + 1e-5
    sat_hp_ratio = sat_hp / val_hp

    return np.array(
        [
            fft_low_mid,
            fft_mid_high,
            fft_high,
            fft_slope,
            fft_aniso,
            ela90_mean,
            ela90_std,
            ela90_p95,
            ela75_mean,
            ela_cb_ratio,
            srm1_std,
            srm2_std,
            srm3_kurt,
            cr_ratio,
            cb_ratio,
            rg_corr,
            gb_corr,
            rb_corr,
            sharp_ratio,
            noise_grid_cv,
            blk_h,
            blk_v,
            sat_std,
            sat_hp_ratio,
        ],
        dtype=np.float32,
    )
