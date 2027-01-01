
import pytest
import torch

from industrialinspect.models import (
    ConvAutoencoder,
)


@pytest.fixture
def model():
    return ConvAutoencoder(
        input_channels=3,
        latent_channels=64,
    )


def test_output_shape(model):

    images = torch.rand(
        2, 3, 256, 256
    )

    output = model(images)

    assert output.shape == images.shape


def test_latent_shape(model):

    images = torch.rand(
        2, 3, 256, 256
    )

    latent = model.encode(images)

    assert latent.shape == (
        2, 64, 16, 16
    )


def test_output_range(model):

    images = torch.rand(
        1, 3, 256, 256
    )

    with torch.inference_mode():
        output = model(images)

    assert output.min().item() >= 0
    assert output.max().item() <= 1


def test_parameter_count(model):

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    assert parameters == 214819


def test_backward_pass(model):

    images = torch.rand(
        2, 3, 64, 64
    )

    reconstruction = model(images)

    loss = torch.nn.functional.mse_loss(
        reconstruction,
        images,
    )

    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_optimizer_updates_weights(model):

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    images = torch.rand(
        2, 3, 64, 64
    )

    optimizer.zero_grad()

    output = model(images)

    loss = torch.nn.functional.mse_loss(
        output,
        images,
    )

    loss.backward()

    optimizer.step()

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
        )
    )
