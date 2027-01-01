
import argparse

import numpy as np
import torch

from torch.utils.data import DataLoader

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


def print_statistics(name, scores):

    print(f"\n{name}")

    print("Samples:", len(scores))
    print("Mean:", np.mean(scores))
    print("Std:", np.std(scores))
    print("Min:", np.min(scores))
    print("Median:", np.median(scores))
    print("Max:", np.max(scores))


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

    inference_config = load_config(
        "configs/inference.yaml"
    )["inference"]

    score_config = inference_config["anomaly_score"]

    root = get_dataset_root(dataset_config)

    detector = AutoencoderDetector(
        checkpoint_path=args.checkpoint,
        device=inference_config["device"],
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

    dataset = MVTecAD2Dataset(
        root=root,
        category=detector.category,
        split="test_public",
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        pin_memory=detector.device.type == "cuda",
    )

    normal_scores = []
    anomaly_scores = []

    print("Device:", detector.device)
    print("Category:", detector.category)
    print("Checkpoint epoch:", detector.epoch)
    print("Score method:", detector.score_method)
    print("Test samples:", len(dataset))

    for batch in loader:

        result = detector.predict(
            batch["image"]
        )

        scores = (
            result["anomaly_scores"]
            .cpu()
            .numpy()
        )

        labels = batch["label"].numpy()

        assert torch.isfinite(
            result["anomaly_maps"]
        ).all()

        assert torch.isfinite(
            result["anomaly_scores"]
        ).all()

        assert (
            result["anomaly_maps"].shape[0]
            == len(labels)
        )

        for score, label in zip(
            scores,
            labels,
        ):

            if label == 0:
                normal_scores.append(score)

            else:
                anomaly_scores.append(score)

    normal_scores = np.asarray(normal_scores)
    anomaly_scores = np.asarray(anomaly_scores)

    print_statistics(
        "Normal samples:",
        normal_scores,
    )

    print_statistics(
        "Anomalous samples:",
        anomaly_scores,
    )

    separation_ratio = (
        anomaly_scores.mean()
        / max(normal_scores.mean(), 1e-12)
    )

    print(
        "\nMean score separation ratio:",
        separation_ratio,
    )

    print("\nAnomaly Detector Test: SUCCESS")


if __name__ == "__main__":
    main()
