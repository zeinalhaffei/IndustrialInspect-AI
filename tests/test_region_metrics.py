
import numpy as np
import pytest

from industrialinspect.evaluation.region_metrics import (
    AUPROAccumulator,
)


def test_perfect_region_detection():

    accumulator = AUPROAccumulator()

    mask = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    mask[2:4, 2:4] = 1

    scores = mask.astype(np.float32)

    accumulator.update(scores, mask)

    assert accumulator.compute(
        max_fpr=0.05
    ) == pytest.approx(1.0)

    assert accumulator.compute(
        max_fpr=0.30
    ) == pytest.approx(1.0)


def test_region_count():

    accumulator = AUPROAccumulator()

    mask = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    mask[1:3, 1:3] = 1
    mask[7:9, 7:9] = 1

    scores = mask.astype(np.float32)

    accumulator.update(scores, mask)

    assert accumulator.num_regions == 2


def test_equal_region_weight():

    accumulator = AUPROAccumulator()

    mask = np.zeros(
        (20, 20),
        dtype=np.uint8,
    )

    # Small region: 1 pixel
    mask[1, 1] = 1

    # Large region: 25 pixels
    mask[10:15, 10:15] = 1

    scores = np.zeros(
        (20, 20),
        dtype=np.float32,
    )

    # Detect only the small region
    scores[1, 1] = 1.0

    accumulator.update(scores, mask)

    fpr, pro = accumulator.compute_curve()

    assert pro[1] == pytest.approx(0.5)

    assert accumulator.num_regions == 2


def test_invalid_fpr():

    accumulator = AUPROAccumulator()

    with pytest.raises(ValueError):

        accumulator.compute(
            max_fpr=0
        )


def test_no_defect_regions():

    accumulator = AUPROAccumulator()

    scores = np.zeros((10, 10))
    mask = np.zeros((10, 10))

    accumulator.update(scores, mask)

    with pytest.raises(ValueError):

        accumulator.compute()
