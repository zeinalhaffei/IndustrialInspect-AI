
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import argparse
import json

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tqdm import tqdm

from industrialinspect.evaluation.region_metrics import (
    AUPROAccumulator,
)

from industrialinspect.config import (
    load_config,
    get_dataset_root,
)

from industrialinspect.datasets import (
    MVTecAD2Dataset,
)

from industrialinspect.preprocessing import (
    ImagePreprocessor,
)

from industrialinspect.inference import (
    AutoencoderDetector,
)

from industrialinspect.evaluation.pixel_metrics import (
    PixelMetricsAccumulator,
)

from industrialinspect.visualization.anomaly_visualizer import (
    resize_anomaly_map,
    save_visualization,
)


def tensor_to_bgr(tensor):

    image = (
        tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    image = (
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--max-visualizations",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    dataset_config = load_config(
        "configs/dataset.yaml"
    )

    config = load_config(
        "configs/inference.yaml"
    )["inference"]

    root = get_dataset_root(
        dataset_config
    )

    detector = AutoencoderDetector(
        checkpoint_path=args.checkpoint,
        device=config["device"],
        score_method=config["anomaly_score"]["method"],
        topk_ratio=config["anomaly_score"]["topk_ratio"],
    )

    preprocess_config = (
        detector.preprocessing_config
    )

    transform = ImagePreprocessor(
        image_size=preprocess_config["image_size"],
        normalization=preprocess_config["normalization"],
    )

    # Keep original images and masks
    dataset = MVTecAD2Dataset(
        root=root,
        category=detector.category,
        split="test_public",
        transform=None,
    )

    accumulator = PixelMetricsAccumulator(
        num_bins=65536,
    )

    region_accumulator = AUPROAccumulator(
        num_bins=65536,
    )

    run_name = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path("outputs/evaluation/pixel/autoencoder")
        / detector.category
        / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    visualization_dir = (
        output_dir / "visualizations"
    )

    saved_counts = {
        0: 0,
        1: 0,
    }

    print("Category:", detector.category)
    print("Device:", detector.device)
    print("Checkpoint epoch:", detector.epoch)
    print("Test samples:", len(dataset))

    for index in tqdm(
        range(len(dataset)),
        desc="Pixel evaluation",
    ):

        original_sample = dataset[index]

        original_image = (
            original_sample["image"]
        )

        original_mask = (
            original_sample["mask"]
            .squeeze(0)
            .numpy()
        )

        height, width = (
            original_image.shape[-2:]
        )

        processed_sample = transform(
            original_sample
        )

        result = detector.predict(
            processed_sample["image"]
        )

        anomaly_map = (
            result["anomaly_maps"][0, 0]
            .cpu()
            .numpy()
        )

        original_anomaly_map = (
            resize_anomaly_map(
                anomaly_map,
                (height, width),
            )
        )

        accumulator.update(
            original_anomaly_map,
            original_mask,
        )

        region_accumulator.update(
            original_anomaly_map,
            original_mask,
        )

        label = int(
            original_sample["label"].item()
        )

        if (
            saved_counts[label]
            < args.max_visualizations
        ):

            image_bgr = tensor_to_bgr(
                original_image
            )

            reconstruction_bgr = (
                tensor_to_bgr(
                    result["reconstructions"][0]
                )
            )

            class_name = (
                "normal"
                if label == 0
                else "anomalous"
            )

            filename = (
                f"{index:04d}_{class_name}.png"
            )

            save_visualization(
                image=image_bgr,
                reconstruction=reconstruction_bgr,
                mask=original_mask,
                anomaly_map=original_anomaly_map,
                output_path=(
                    visualization_dir
                    / filename
                ),
                alpha=config["visualization"][
                    "heatmap_alpha"
                ],
                max_score=0.3,
            )

            saved_counts[label] += 1

    metrics = accumulator.compute()

    fpr, pro = region_accumulator.compute_curve()

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        pro,
        label="Autoencoder",
    )

    plt.axvline(
        0.05,
        linestyle="--",
        label="FPR = 0.05",
    )

    plt.xlim(0, 0.30)
    plt.ylim(0, 1.02)

    plt.xlabel("False Positive Rate")
    plt.ylabel("Per-Region Overlap")
    plt.title("PRO Curve")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "pro_curve.png",
        dpi=180,
    )

    plt.close()

    metrics.update({
        "aupro_005": region_accumulator.compute(
            max_fpr=0.05
        ),
        "aupro_030": region_accumulator.compute(
            max_fpr=0.30
        ),
        "defect_regions": (
            region_accumulator.num_regions
        ),
    })

    results = {
        "model": "convolutional_autoencoder",
        "category": detector.category,
        "checkpoint_epoch": detector.epoch,
        "checkpoint": str(args.checkpoint),
        "test_samples": len(dataset),
        "evaluation_resolution": "original",
        "anomaly_map_interpolation": "bilinear",
        **metrics,
    }

    with (output_dir / "pixel_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    print("\nPixel-level Evaluation")

    for key, value in metrics.items():

        if isinstance(value, float):

            print(
                f"{key}: {value:.8f}"
            )

        else:

            print(
                f"{key}: {value}"
            )

    print(
        "\nSaved visualizations:",
        sum(saved_counts.values()),
    )

    print(
        "Results saved to:",
        output_dir,
    )


if __name__ == "__main__":
    main()
