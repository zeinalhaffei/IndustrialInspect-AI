
## Dataset

This project uses the MVTec AD 2 dataset.

The dataset contains eight categories of industrial and
consumer products with normal and anomalous samples.

### Dataset Overview

![MVTec AD 2 Overview](docs/assets/dataset_samples/mvtec_ad2_overview.png)

Detailed dataset statistics are available in:

[Dataset Analysis](docs/dataset_analysis.md)

**Important:** The dataset is not included in this repository.
Users must download it from the official MVTec website.

Dataset license: CC BY-NC-SA 4.0.

## Model Benchmark

Initial experiments on the MVTec AD 2 `can` category using the public test split.

| Model | Image AUROC | Pixel AUROC | AUPRO@0.05 | GPU Latency (B1) |
|---|---:|---:|---:|---:|
| Convolutional Autoencoder | 60.02% | 81.21% | 13.04% | 1.36 ms |
| PatchCore | Pending | Pending | Pending | Pending |
| EfficientAD | Pending | Pending | Pending | Pending |

The autoencoder serves as a lightweight reconstruction-based baseline. Subsequent experiments will investigate feature-based anomaly detection and teacher-student architectures to improve small-defect localization while maintaining computational efficiency.

Detailed experimental results: [Autoencoder Baseline](docs/results/autoencoder.md).

## Implemented Features

- MVTec AD 2 dataset loader and validation.
- Configurable image preprocessing.
- PyTorch convolutional autoencoder.
- Training and validation pipelines.
- TensorBoard integration and checkpoint management.
- Validation-based anomaly threshold calibration.
- Image-level, pixel-level, and region-level evaluation.
- Anomaly heatmap generation.
- CPU and GPU inference benchmarking.
- Automated unit tests.
