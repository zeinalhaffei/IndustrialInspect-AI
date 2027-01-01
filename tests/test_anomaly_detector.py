
import pytest
import torch

from industrialinspect.models import (
    ConvAutoencoder,
)

from industrialinspect.inference import (
    AutoencoderDetector,
)


@pytest.fixture
def checkpoint_path(tmp_path):

    model = ConvAutoencoder()

    path = tmp_path / "test_model.pt"

    torch.save(
        {
            "epoch": 1,
            "category": "can",
            "model_config": {
                "input_channels": 3,
                "latent_channels": 64,
            },
            "preprocessing_config": {
                "image_size": [256, 256],
                "normalization": "zero_one",
            },
            "model_state_dict": model.state_dict(),
        },
        path,
    )

    return path


def test_checkpoint_loading(checkpoint_path):

    detector = AutoencoderDetector(
        checkpoint_path,
        device="cpu",
    )

    assert detector.category == "can"
    assert detector.epoch == 1
    assert not detector.model.training


def test_zero_reconstruction_error(
    checkpoint_path,
):

    detector = AutoencoderDetector(
        checkpoint_path,
        device="cpu",
    )

    images = torch.rand(1, 3, 16, 16)

    anomaly_map = detector.compute_anomaly_map(
        images,
        images,
    )

    assert torch.count_nonzero(
        anomaly_map
    ).item() == 0


def test_anomaly_map_values(
    checkpoint_path,
):

    detector = AutoencoderDetector(
        checkpoint_path,
        device="cpu",
    )

    images = torch.zeros(1, 3, 4, 4)

    reconstruction = torch.ones_like(
        images
    )

    anomaly_map = detector.compute_anomaly_map(
        images,
        reconstruction,
    )

    assert anomaly_map.shape == (
        1, 1, 4, 4
    )

    assert torch.allclose(
        anomaly_map,
        torch.ones_like(anomaly_map),
    )


@pytest.mark.parametrize(
    "method, expected",
    [
        ("mean", 0.45),
        ("max", 0.9),
        ("topk", 0.75),
    ],
)
def test_score_methods(
    checkpoint_path,
    method,
    expected,
):

    detector = AutoencoderDetector(
        checkpoint_path,
        device="cpu",
        score_method=method,
        topk_ratio=0.5,
    )

    anomaly_map = torch.tensor(
        [[[[0.1, 0.2],
           [0.6, 0.9]]]]
    )

    score = detector.compute_anomaly_score(
        anomaly_map
    )

    assert score.item() == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_predict_shapes(checkpoint_path):

    detector = AutoencoderDetector(
        checkpoint_path,
        device="cpu",
    )

    images = torch.rand(
        2, 3, 64, 64
    )

    result = detector.predict(images)

    assert result["reconstructions"].shape == (
        2, 3, 64, 64
    )

    assert result["anomaly_maps"].shape == (
        2, 1, 64, 64
    )

    assert result["anomaly_scores"].shape == (
        2,
    )


def test_invalid_score_method(
    checkpoint_path,
):

    with pytest.raises(ValueError):

        AutoencoderDetector(
            checkpoint_path,
            device="cpu",
            score_method="invalid",
        )
