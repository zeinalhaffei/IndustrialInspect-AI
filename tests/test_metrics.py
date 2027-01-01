
import numpy as np
import pytest

from industrialinspect.evaluation.metrics import (
    calibrate_threshold,
    compute_image_metrics,
)

from industrialinspect.evaluation.pixel_metrics import (
    PixelMetricsAccumulator,
)


def test_threshold_calibration():

    scores = [0.1, 0.2, 0.3, 0.4]

    threshold = calibrate_threshold(
        scores,
        quantile=0.5,
    )

    assert threshold == pytest.approx(
        0.25
    )


def test_empty_validation_scores():

    with pytest.raises(ValueError):
        calibrate_threshold([])


def test_perfect_image_classification():

    labels = [0, 0, 1, 1]

    scores = [0.1, 0.2, 0.8, 0.9]

    metrics, predictions = (
        compute_image_metrics(
            labels,
            scores,
            threshold=0.5,
        )
    )

    assert metrics["image_auroc"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0

    assert predictions.tolist() == labels


def test_reversed_image_ranking():

    labels = [0, 0, 1, 1]

    scores = [0.8, 0.9, 0.1, 0.2]

    metrics, _ = compute_image_metrics(
        labels,
        scores,
        threshold=0.5,
    )

    assert metrics["image_auroc"] == 0.0
    assert metrics["accuracy"] == 0.0


def test_confusion_matrix():

    labels = [0, 0, 1, 1]

    scores = [0.1, 0.8, 0.2, 0.9]

    metrics, _ = compute_image_metrics(
        labels,
        scores,
        threshold=0.5,
    )

    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 1


def test_perfect_pixel_detection():

    accumulator = PixelMetricsAccumulator()

    anomaly_map = np.array([
        [0.1, 0.2],
        [0.8, 0.9],
    ])

    mask = np.array([
        [0, 0],
        [1, 1],
    ])

    accumulator.update(
        anomaly_map,
        mask,
    )

    metrics = accumulator.compute()

    assert metrics["pixel_auroc"] == 1.0

    assert metrics[
        "pixel_average_precision"
    ] == 1.0


def test_pixel_class_counts():

    accumulator = PixelMetricsAccumulator()

    scores = np.zeros((4, 4))

    mask = np.zeros((4, 4))

    mask[0, 0] = 1

    accumulator.update(scores, mask)

    metrics = accumulator.compute()

    assert metrics["normal_pixels"] == 15
    assert metrics["anomalous_pixels"] == 1

    assert metrics[
        "anomaly_pixel_ratio"
    ] == pytest.approx(1 / 16)


def test_histogram_against_sklearn():

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
    )

    rng = np.random.default_rng(42)

    scores = rng.random((32, 32)).astype(
        np.float32
    )

    mask = rng.integers(
        0, 2, size=(32, 32)
    )

    accumulator = PixelMetricsAccumulator()

    accumulator.update(scores, mask)

    metrics = accumulator.compute()

    expected_auc = roc_auc_score(
        mask.ravel(),
        scores.ravel(),
    )

    expected_ap = average_precision_score(
        mask.ravel(),
        scores.ravel(),
    )

    assert metrics["pixel_auroc"] == pytest.approx(
        expected_auc,
        abs=1e-3,
    )

    assert metrics[
        "pixel_average_precision"
    ] == pytest.approx(
        expected_ap,
        abs=1e-3,
    )
