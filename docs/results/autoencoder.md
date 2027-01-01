# Convolutional Autoencoder — Baseline Results

## Overview

A lightweight convolutional autoencoder was implemented as a reconstruction-based baseline for industrial anomaly detection on MVTec AD 2.

The model was trained exclusively on normal images and evaluated on the public test split of the `can` category.

## Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | MVTec AD 2 |
| Category | can |
| Training images | 412 |
| Validation images | 46 |
| Test images | 162 |
| Normal test images | 72 |
| Anomalous test images | 90 |
| Input resolution | 256 × 256 |
| Parameters | 214,819 |
| Epochs | 30 |
| Best epoch | 29 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 4 |
| Random seed | 42 |
| Training loss | MSE |
| Anomaly map | Mean absolute reconstruction error |
| Image scoring | Top-K mean (1%) |
| Threshold calibration | Validation quantile (99%) |

## Training Results

| Metric | Value |
|---|---:|
| Initial training loss | 0.052335 |
| Final training loss | 0.002394 |
| Best validation loss | 0.002432 |
| Peak allocated GPU memory | 35.72 MiB |

## Image-Level Evaluation

| Metric | Value |
|---|---:|
| AUROC | 0.600154 |
| Average Precision | 0.617631 |
| Accuracy | 0.456790 |
| Precision | 0.529412 |
| Recall | 0.200000 |
| F1-Score | 0.290323 |
| Specificity | 0.777778 |
| Threshold | 0.241913 |

### Confusion Matrix

| Actual / Predicted | Normal | Anomalous |
|---|---:|---:|
| Normal | 56 | 16 |
| Anomalous | 72 | 18 |

## Pixel-Level and Region-Level Evaluation

| Metric | Value |
|---|---:|
| Pixel AUROC | 0.812064 |
| Pixel Average Precision | 0.00031650 |
| AUPRO@0.05 | 0.130365 |
| AUPRO@0.30 | 0.460044 |
| Defect regions | 96 |
| Normal pixels | 370,246,668 |
| Anomalous pixels | 15,348 |

Anomaly maps were resized to the original image resolution before evaluation. Pixel and region metrics were approximated using 65,536 histogram bins. These results have not been independently verified against the official dataset evaluation implementation.

## Inference Benchmark

Hardware: NVIDIA GeForce GTX 1050 Ti (4 GB).

Input resolution: 256 × 256.

Benchmark protocol: 50 warm-up iterations and 300 timed iterations.

| Device | Batch | Mean Latency | P95 Latency | Throughput | Peak Allocated GPU Memory |
|---|---:|---:|---:|---:|---:|
| GPU | 1 | 1.3606 ms | 1.4952 ms | 734.97 FPS | 3.82 MiB |
| GPU | 4 | 4.6142 ms | 4.7330 ms | 866.88 FPS | 12.82 MiB |
| CPU | 1 | 47.1727 ms | 53.7920 ms | 21.20 FPS | N/A |

The benchmark measures model inference, anomaly map generation, and image scoring using preallocated input tensors. Image decoding, preprocessing, host-to-device transfer, and visualization are excluded.

## Evaluation Figures

![Score distribution](../assets/autoencoder/score_distribution.png)

![ROC curve](../assets/autoencoder/roc_curve.png)

![Confusion matrix](../assets/autoencoder/confusion_matrix.png)

![PRO curve](../assets/autoencoder/pro_curve.png)

## Limitations

- Reconstruction errors frequently highlight normal edges, text, textures, and reflections.
- Resizing high-resolution images to 256 × 256 can remove small defect details.
- Low reconstruction loss does not necessarily translate into strong anomaly detection performance.
- Extreme pixel-level class imbalance limits practical localization performance.
- Results are limited to the public test split of a single category.

## Conclusion

The convolutional autoencoder provides a computationally efficient baseline with low latency and memory consumption. However, its anomaly detection and localization performance is insufficient for production deployment.

These results establish a reference for subsequent feature-based and teacher-student anomaly detection approaches, including PatchCore and EfficientAD.