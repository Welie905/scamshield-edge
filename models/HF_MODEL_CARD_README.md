---
license: mit
library_name: onnx
pipeline_tag: image-classification
tags:
  - onnx
  - edge-ai
  - deepfake-detection
  - digital-forensics
  - anti-scam
  - taiwan-165
datasets:
  - Hemg/deepfake-and-real-images
  - deanngkl/raf-db-7emotions
metrics:
  - accuracy
  - roc_auc
---

# ScamShield-Forensic-MetaFusion-MLP-v2 (`scamshield_meta_fusion.onnx`)

**ScamShield-Forensic-MetaFusion-MLP-v2** is an ultra-lightweight (**3,491 bytes**, **0 MB extra GPU VRAM**) CPU ONNX meta-classifier created for **ScamShield Edge** (an offline multimodal anti-scam verification desktop & mobile companion system designed for consumer 4 GB VRAM / 8–16 GB RAM Windows laptops).

Instead of training a massive monolithic vision backbone, this model fuses **4 neural logit signals** (from quantized open-source Vision Transformers with 3-view test-time augmentation) with **24 interpretable digital signal forensics features** (2D-FFT spectral ratios & azimuthal anisotropy, multi-scale JPEG Error Level Analysis, SRM high-pass noise residuals, YCbCr chroma noise, RGB Bayer CFA correlations, and 8×8 block boundary discontinuities), hardened with real expressive human faces from RAF-DB to suppress false alarms on laughter, anger, or surprise.

---

## Model Specifications

| Property | Value |
| :--- | :--- |
| **ONNX File Size** | `3,491 bytes` (~3.4 KB) |
| **Architecture** | `StandardScaler(28) -> Linear(28, 24) -> ReLU -> Linear(24, 1) -> Sigmoid` |
| **Input Tensor** | `features`: `float32[N, 28]` |
| **Output Tensor** | `fake_prob`: `float32[N, 1]` (`0.0` = Real, `1.0` = Synthetic / Manipulated) |
| **Inference Device & Latency** | `CPUExecutionProvider` (~0.03 ms per face, +0 MB GPU VRAM) |
| **License** | MIT |
| **Source Repository** | https://github.com/Welie905/scamshield-edge |

### 28 Input Features (`scamshield_meta_fusion_config.json`)
1. **Neural Logit Features (4 dims)**:
   - `0..2`: `Deep-Fake-Detector-v2` calibrated logit difference (`logit[0] - logit[1]`) across original crop, horizontal mirror, and 85% center crop (zero-extra-VRAM 3-View TTA).
   - `3`: `CommunityForensics-DeepfakeDet-ViT` logit (`CVPR 2025` backbone).
2. **Digital Signal & Noise Forensics (24 dims)**:
   - `4..8`: 2D-FFT low/mid/high radial energy ratios, log-spectrum slope, azimuthal anisotropy.
   - `9..13`: Multi-scale ELA (`q=90`, `q=75`) mean, std, 95th percentile, center-vs-border seam ratio.
   - `14..16`: Spatial Rich Model (SRM) high-pass residual stds and kurtosis.
   - `17..21`: YCbCr Cr/Cb chroma noise ratios and R-G / G-B / R-B sensor CFA noise correlations.
   - `22..27`: Center-to-border Laplacian sharpness ratio, 4×4 local noise CV, horizontal/vertical 8×8 JPEG grid discontinuity, HSV saturation std and high-pass ratio.

---

## Empirical Evaluation & Known Limitations

We explicitly separate **in-distribution holdout benchmarks** from **cross-dataset / cross-compression diagnostics** so downstream users understand both strengths and real-world boundaries:

| Evaluation Split | Samples | Protocol | Accuracy / Specificity | ROC-AUC | False Positive Rate (FPR) | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Primary Dev CV (`Hemg/deepfake-and-real-images`)** | 1,000 | Strict 5-Fold OOF | 88.20% (±1.99%) | 0.9568 | 10.40% | Zero data leakage across folds |
| **Unseen Holdout (`Hemg/deepfake-and-real-images`)** | 3,000 | Disjoint unseen split (in-distribution) | 91.33% (±1.01%) | 0.9685 | 8.40% | Same upstream dataset family; reflects in-distribution performance |
| **Expressive Real Human Faces (`RAF-DB`)** | 1,500 | Unseen real negative test (6 emotions: anger, disgust, happiness, neutral, sadness, surprise) | 100.0% specificity (95% lower bound 99.74%) | — | 0.00% | Reduced raw backbone expressive-face FPR from 73.07% -> 0.00% |
| **LINE Compression Robustness (`JPEG q=65`)** | 500 | Recompressed holdout faces | 84.00% (±3.21%) | 0.9641 | 12.00% | Simulates messaging-app recompression |
| **Cross-Dataset Video Face-Swap (`FaceForensics++`)** | 600 | Cross-generator & heavy video compression | 55.50% | 0.7120 | — | Demonstrates cross-domain compression drift; motivates multimodal fusion with text/URL/audio |

### Important Limitations
1. **In-Distribution vs. Cross-Dataset Generalization**: Upstream ViT backbones show strong separation on image-level GAN/Diffusion portraits (`AUC ~0.96`) but degrade under heavy H.264 video compression and unseen face-swap pipelines (`FaceForensics++ AUC 0.7120`). Never rely on single-frame visual scores as standalone legal proof.
2. **Flat Digital UI Screenshots**: Pure chat/app UI screenshots contain synthetic solid-color blocks that camera-vs-AI classifiers misinterpret. ScamShield Edge pairs this model with an 8×8 block flatness guard and offline OCR / URL phishing verification.
3. **RAF-DB Emotion Coverage**: The 1,500-image unseen RAF-DB split covers 6 emotion classes present in the sampled subset (`anger`, `disgust`, `happiness`, `neutral`, `sadness`, `surprise`; `fear` had 0 samples in that split).
