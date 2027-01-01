
import torch

from industrialinspect.config import load_config
from industrialinspect.models import ConvAutoencoder


def main():

    config = load_config(
        "configs/autoencoder.yaml"
    )

    model_config = config["model"]

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = ConvAutoencoder(
        input_channels=model_config["input_channels"],
        latent_channels=model_config["latent_channels"],
    ).to(device)

    model.eval()

    images = torch.rand(
        4, 3, 256, 256,
        device=device,
    )

    with torch.inference_mode():

        latent = model.encode(images)

        reconstruction = model(images)

        loss = torch.nn.functional.mse_loss(
            reconstruction,
            images,
        )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Device:", device)

    print("\nInput shape:", images.shape)
    print("Latent shape:", latent.shape)
    print("Output shape:", reconstruction.shape)

    print("\nOutput min:", reconstruction.min().item())
    print("Output max:", reconstruction.max().item())

    print("\nTotal parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    print("Reconstruction loss:", loss.item())

    if device.type == "cuda":

        memory = torch.cuda.max_memory_allocated()

        print(
            "Peak allocated GPU memory:",
            round(memory / 1024**2, 2),
            "MiB",
        )

    assert reconstruction.shape == images.shape

    assert torch.isfinite(loss)

    assert reconstruction.min() >= 0
    assert reconstruction.max() <= 1

    print("\nAutoencoder Test: SUCCESS")


if __name__ == "__main__":
    main()
