
from pathlib import Path

import cv2
import numpy as np


def resize_anomaly_map(
    anomaly_map,
    original_size,
):

    height, width = original_size

    resized = cv2.resize(
        anomaly_map,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    return np.clip(
        resized,
        0.0,
        1.0,
    )


def create_heatmap(
    anomaly_map,
    max_score=0.3,
):

    if max_score <= 0:
        raise ValueError(
            "max_score must be positive"
        )

    normalized = np.clip(
        anomaly_map / max_score,
        0.0,
        1.0,
    )

    heatmap_uint8 = (
        normalized * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    return heatmap


def create_overlay(
    image,
    heatmap,
    alpha=0.45,
):

    return cv2.addWeighted(
        image,
        1.0 - alpha,
        heatmap,
        alpha,
        0,
    )


def add_title(image, title):

    image = image.copy()

    cv2.rectangle(
        image,
        (0, 0),
        (image.shape[1], 35),
        (20, 20, 20),
        -1,
    )

    cv2.putText(
        image,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return image


def save_visualization(
    image,
    reconstruction,
    mask,
    anomaly_map,
    output_path,
    alpha=0.45,
    max_score=0.3,
):

    height, width = image.shape[:2]

    reconstruction = cv2.resize(
        reconstruction,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    heatmap = create_heatmap(
        anomaly_map,
        max_score=max_score,
    )

    overlay = create_overlay(
        image,
        heatmap,
        alpha=alpha,
    )

    mask_image = (
        (mask > 0).astype(np.uint8) * 255
    )

    mask_image = cv2.cvtColor(
        mask_image,
        cv2.COLOR_GRAY2BGR,
    )

    panel_width = 480

    panel_height = max(
        100,
        round(height * panel_width / width),
    )

    panels = [
        (image, "Original"),
        (reconstruction, "Reconstruction"),
        (mask_image, "Ground Truth"),
        (heatmap, "Anomaly Heatmap"),
        (overlay, "Overlay"),
    ]

    resized_panels = []

    for panel, title in panels:

        interpolation = (
            cv2.INTER_NEAREST
            if title == "Ground Truth"
            else cv2.INTER_AREA
        )

        panel = cv2.resize(
            panel,
            (panel_width, panel_height),
            interpolation=interpolation,
        )

        panel = add_title(panel, title)

        resized_panels.append(panel)

    montage = np.hstack(
        resized_panels
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(
        str(output_path),
        montage,
    ):
        raise IOError(
            f"Cannot save {output_path}"
        )
