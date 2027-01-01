
import pytest
import torch

from industrialinspect.preprocessing import (
    ImagePreprocessor,
)


@pytest.fixture
def sample():

    image = torch.rand(3, 512, 512)

    mask = torch.zeros(1, 512, 512)
    mask[:, 100:150, 100:150] = 1.0

    return {
        "image": image,
        "mask": mask,
        "label": torch.tensor(1),
        "category": "can",
    }


def test_output_shape(sample):

    transform = ImagePreprocessor(
        image_size=(256, 256)
    )

    result = transform(sample)

    assert result["image"].shape == (3, 256, 256)
    assert result["mask"].shape == (1, 256, 256)


def test_image_range(sample):

    transform = ImagePreprocessor()

    result = transform(sample)

    assert result["image"].min() >= 0.0
    assert result["image"].max() <= 1.0


def test_binary_mask(sample):

    transform = ImagePreprocessor()

    result = transform(sample)

    values = set(
        torch.unique(result["mask"]).tolist()
    )

    assert values.issubset({0.0, 1.0})
    assert torch.count_nonzero(result["mask"]) > 0


def test_original_size(sample):

    transform = ImagePreprocessor()

    result = transform(sample)

    assert result["original_size"] == (512, 512)


def test_imagenet_normalization(sample):

    transform = ImagePreprocessor(
        normalization="imagenet"
    )

    result = transform(sample)

    resized = transform.resize_image(
        sample["image"]
    )

    expected = (
        resized - transform.mean
    ) / transform.std

    assert torch.allclose(
        result["image"],
        expected
    )


def test_invalid_normalization():

    with pytest.raises(ValueError):

        ImagePreprocessor(
            normalization="invalid"
        )


def test_original_sample_unchanged(sample):

    transform = ImagePreprocessor()

    transform(sample)

    assert sample["image"].shape == (3, 512, 512)
    assert sample["mask"].shape == (1, 512, 512)
    assert "original_size" not in sample
