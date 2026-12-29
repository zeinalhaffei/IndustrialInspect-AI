
# MVTec AD 2 — Dataset Analysis

## 1. Dataset Overview

Dataset: MVTec AD 2
Total files: 8,709
Categories: 8
Dataset size: approximately 31 GB

Dataset location: Configured locally via MVTEC_AD2_ROOT.

## 2. Dataset Categories

- Can
- Fabric
- Fruit Jelly
- Rice
- Sheet Metal
- Vial
- Wallplugs
- Walnuts

## 3. Dataset Distribution

| Category | Train Good | Validation Good | Test Good | Test Bad | Masks |
|---|---:|---:|---:|---:|---:|
| Can | 412 | 46 | 72 | 90 | 90 |
| Fabric | 387 | 43 | 66 | 90 | 90 |
| Fruit Jelly | 263 | 37 | 20 | 60 | 60 |
| Rice | 313 | 35 | 42 | 90 | 90 |
| Sheet Metal | 137 | 19 | 24 | 90 | 90 |
| Vial | 291 | 41 | 35 | 105 | 105 |
| Wallplugs | 293 | 33 | 60 | 90 | 90 |
| Walnuts | 432 | 48 | 60 | 90 | 90 |
| **Total** | **2,528** | **302** | **379** | **705** | **705** |

## 4. Additional Test Sets

| Split | Images |
|---|---:|
| Test Private | 2,045 |
| Test Private Mixed | 2,045 |

These sets are reserved for official evaluation.

## 5. Image Properties

| Category | Resolution |
|---|---|
| Can | 2232 × 1024 |
| Fabric | 2448 × 2048 |
| Fruit Jelly | 2100 × 1520 |
| Rice | 2448 × 2048 |
| Sheet Metal | 4224 × 1056 |
| Vial | 1400 × 1900 |
| Wallplugs | 2448 × 2048 |
| Walnuts | 2448 × 2048 |

## 6. Ground Truth

Ground truth masks are stored under:

`test_public/ground_truth/bad/`

Mask naming convention:

`image_name_mask.png`

The inspected masks contain binary values:
- 0: Background
- 255: Anomaly

The inspected image-mask pairs have matching dimensions.

## 7. Training Strategy

- Training: Normal images only.
- Validation: Normal images only.
- Public testing: Normal and anomalous images.
- Ground truth: Pixel-level evaluation.
- Private testing: Reserved for official evaluation.

## 8. Initial Observations

- High-resolution industrial images.
- Significant variation in image dimensions.
- Small and large defect regions.
- Different industrial materials and product geometries.
- Potential challenges involving illumination and transparent objects.

## 9. License and Citation

License: CC BY-NC-SA 4.0.

Paper:

Heckler-Kram et al. (2025).
The MVTec AD 2 Dataset: Advanced Scenarios for
Unsupervised Anomaly Detection.

https://arxiv.org/abs/2503.21622

Commercial use requires contacting MVTec Software GmbH.
