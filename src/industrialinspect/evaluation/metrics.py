
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def calibrate_threshold(
    normal_scores,
    quantile=0.99,
):

    scores = np.asarray(
        normal_scores,
        dtype=np.float64,
    )

    if scores.size == 0:
        raise ValueError("No validation scores")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid validation scores")

    if not 0 < quantile < 1:
        raise ValueError("Invalid quantile")

    return float(
        np.quantile(scores, quantile)
    )


def compute_image_metrics(
    labels,
    scores,
    threshold,
):

    labels = np.asarray(labels)
    scores = np.asarray(scores)

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Expected 1D arrays")

    if len(labels) != len(scores):
        raise ValueError("Length mismatch")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both classes are required")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid anomaly scores")

    predictions = (
        scores > threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = tn / max(tn + fp, 1)

    metrics = {
        "image_auroc": float(
            roc_auc_score(labels, scores)
        ),
        "image_average_precision": float(
            average_precision_score(labels, scores)
        ),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "specificity": float(specificity),
        "threshold": float(threshold),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    return metrics, predictions
