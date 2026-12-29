
import os

import pytest
import torch

from torch.utils.data import DataLoader

from industrialinspect.datasets import MVTecAD2Dataset


@pytest.fixture
def dataset_root():

    root = os.environ.get("MVTEC_AD2_ROOT")

    if not root:
        pytest.skip("MVTEC_AD2_ROOT is not configured")

    return root


def test_train_dataset(dataset_root):

    dataset = MVTecAD2Dataset(
        root=dataset_root,
        category="can",
        split="train",
    )

    assert len(dataset) == 412

    sample = dataset[0]

    assert sample["image"].ndim == 3
    assert sample["image"].shape[0] == 3

    assert sample["mask"].ndim == 3
    assert sample["label"].item() == 0

    assert sample["image"].dtype == torch.float32

    assert sample["image"].min() >= 0
    assert sample["image"].max() <= 1

    assert torch.count_nonzero(sample["mask"]) == 0


def test_validation_dataset(dataset_root):

    dataset = MVTecAD2Dataset(
        root=dataset_root,
        category="can",
        split="validation",
    )

    assert len(dataset) == 46

    sample = dataset[0]

    assert sample["label"].item() == 0


def test_test_public_dataset(dataset_root):

    dataset = MVTecAD2Dataset(
        root=dataset_root,
        category="can",
        split="test_public",
    )

    assert len(dataset) == 162

    labels = [sample["label"] for sample in dataset.samples]

    assert labels.count(0) == 72
    assert labels.count(1) == 90


def test_anomaly_mask(dataset_root):

    dataset = MVTecAD2Dataset(
        root=dataset_root,
        category="can",
        split="test_public",
    )

    bad_index = next(
        i for i, sample in enumerate(dataset.samples)
        if sample["label"] == 1
    )

    sample = dataset[bad_index]

    assert sample["label"].item() == 1

    assert sample["mask"].shape[0] == 1

    assert set(
        torch.unique(sample["mask"]).tolist()
    ).issubset({0.0, 1.0})

    assert torch.count_nonzero(sample["mask"]) > 0


def test_dataloader_collation(dataset_root):

    dataset = MVTecAD2Dataset(
        root=dataset_root,
        category="can",
        split="train",
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=0,
    )

    batch = next(iter(loader))

    assert batch["image"].shape[0] == 1
    assert batch["mask"].shape[0] == 1

    assert batch["label"].shape == (1,)
