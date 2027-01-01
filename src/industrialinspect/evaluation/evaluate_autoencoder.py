
import argparse
import csv
import json

from pathlib import Path
from datetime import datetime

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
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

from industrialinspect.evaluation.metrics import (
    calibrate_threshold,
    compute_image_metrics,
)


def collect_scores(detector, loader):

    scores = []
    labels = []
    paths = []

    for batch in loader:

        result = detector.predict(
            batch["image"]
        )

        batch_scores = (
            result["anomaly_scores"]
            .cpu()
            .numpy()
        )

        scores.extend(batch_scores.tolist())

        labels.extend(
            batch["label"].tolist()
        )

        paths.extend(batch["image_path"])

    return (
        np.asarray(labels),
        np.asarray(scores),
        paths,
    )


def save_plots(
    labels,
    scores,
    predictions,
    threshold,
    metrics,
    output_dir,
):

    # Score distribution
    plt.figure(figsize=(9, 5))

    bins = np.linspace(
        scores.min(),
        scores.max(),
        21,
    )

    plt.hist(
        scores[labels == 0],
        bins=bins,
        alpha=0.6,
        label="Normal",
        density=True,
    )

    plt.hist(
        scores[labels == 1],
        bins=bins,
        alpha=0.6,
        label="Anomalous",
        density=True,
    )

    plt.axvline(
        threshold,
        linestyle="--",
        label="Validation threshold",
    )

    plt.xlabel("Anomaly Score")
    plt.ylabel("Density")
    plt.title("Anomaly Score Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "score_distribution.png",
        dpi=180,
    )

    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(
        labels,
        scores,
    )

    plt.figure(figsize=(6, 6))

    plt.plot(
        fpr,
        tpr,
        label=(
            f"AUROC = "
            f"{metrics['image_auroc']:.4f}"
        ),
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Image-level ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=180,
    )

    plt.close()

    # Precision-Recall curve
    precision, recall, _ = (
        precision_recall_curve(
            labels,
            scores,
        )
    )

    plt.figure(figsize=(6, 6))

    plt.plot(
        recall,
        precision,
        label=(
            f"AP = "
            f"{metrics['image_average_precision']:.4f}"
        ),
    )

    plt.axhline(
        labels.mean(),
        linestyle="--",
        label="Positive prevalence",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "precision_recall_curve.png",
        dpi=180,
    )

    plt.close()

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predictions,
        labels=[0, 1],
        display_labels=[
            "Normal",
            "Anomalous",
        ],
    )

    plt.title("Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=180,
    )

    plt.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    args = parser.parse_args()

    dataset_config = load_config(
        "configs/dataset.yaml"
    )

    config = load_config(
        "configs/inference.yaml"
    )["inference"]

    score_config = config["anomaly_score"]

    root = get_dataset_root(dataset_config)

    detector = AutoencoderDetector(
        checkpoint_path=args.checkpoint,
        device=config["device"],
        score_method=score_config["method"],
        topk_ratio=score_config["topk_ratio"],
    )

    preprocess_config = (
        detector.preprocessing_config
    )

    transform = ImagePreprocessor(
        image_size=preprocess_config["image_size"],
        normalization=preprocess_config["normalization"],
    )

    val_dataset = MVTecAD2Dataset(
        root=root,
        category=detector.category,
        split="validation",
        transform=transform,
    )

    test_dataset = MVTecAD2Dataset(
        root=root,
        category=detector.category,
        split="test_public",
        transform=transform,
    )

    loader_kwargs = {
        "batch_size": 4,
        "shuffle": False,
        "num_workers": 2,
        "pin_memory": detector.device.type == "cuda",
    }

    val_loader = DataLoader(
        val_dataset,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        **loader_kwargs,
    )

    # Calibrate using normal validation data
    val_labels, val_scores, val_paths = (
        collect_scores(detector, val_loader)
    )

    if not np.all(val_labels == 0):
        raise ValueError(
            "Validation data must be normal"
        )

    quantile = config["threshold"]["quantile"]

    threshold = calibrate_threshold(
        val_scores,
        quantile=quantile,
    )

    print("Category:", detector.category)
    print("Checkpoint epoch:", detector.epoch)
    print("Validation samples:", len(val_scores))
    print("Validation threshold:", threshold)

    # Evaluate public test data
    labels, scores, paths = collect_scores(
        detector,
        test_loader,
    )

    metrics, predictions = compute_image_metrics(
        labels,
        scores,
        threshold,
    )

    run_name = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path("outputs/evaluation/autoencoder")
        / detector.category
        / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "model": "convolutional_autoencoder",
        "category": detector.category,
        "checkpoint_epoch": detector.epoch,
        "checkpoint": str(args.checkpoint),
        "score_method": detector.score_method,
        "topk_ratio": detector.topk_ratio,
        "threshold_quantile": quantile,
        "validation_samples": len(val_scores),
        "test_samples": len(scores),
        **metrics,
    }

    with (output_dir / "metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # Save individual test predictions
    with (output_dir / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "label",
            "anomaly_score",
            "prediction",
        ])

        for path, label, score, pred in zip(
            paths,
            labels,
            scores,
            predictions,
        ):

            relative_path = (
                Path(path).relative_to(root)
            )

            writer.writerow([
                str(relative_path),
                int(label),
                float(score),
                int(pred),
            ])

    # Save validation scores
    with (output_dir / "validation_scores.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "anomaly_score",
        ])

        for path, score in zip(
            val_paths,
            val_scores,
        ):

            writer.writerow([
                str(Path(path).relative_to(root)),
                float(score),
            ])

    save_plots(
        labels,
        scores,
        predictions,
        threshold,
        metrics,
        output_dir,
    )

    print("\nImage-level Evaluation")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
