
import argparse
import csv
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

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

from industrialinspect.models import (
    ConvAutoencoder,
)

from industrialinspect.training.utils import (
    set_seed,
    get_device,
    EarlyStopping,
)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    running_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False,
    )

    for batch in progress:

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        reconstruction = model(images)

        loss = criterion(
            reconstruction,
            images,
        )

        loss.backward()

        optimizer.step()

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.6f}"
        )

    return running_loss / total_samples


@torch.inference_mode()
def validate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    running_loss = 0.0
    total_samples = 0

    for batch in loader:

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        reconstruction = model(images)

        loss = criterion(
            reconstruction,
            images,
        )

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


@torch.inference_mode()
def log_reconstructions(
    model,
    loader,
    writer,
    device,
    epoch,
):

    model.eval()

    batch = next(iter(loader))

    images = batch["image"][:4].to(device)

    reconstructed = model(images)

    error = torch.abs(
        images - reconstructed
    ).mean(dim=1, keepdim=True)

    writer.add_images(
        "Validation/Original",
        images.cpu(),
        epoch,
    )

    writer.add_images(
        "Validation/Reconstructed",
        reconstructed.cpu(),
        epoch,
    )

    writer.add_images(
        "Validation/ReconstructionError",
        error.cpu(),
        epoch,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/autoencoder.yaml",
    )

    parser.add_argument(
        "--category",
        default=None,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    config = load_config(args.config)

    dataset_config = load_config(
        "configs/dataset.yaml"
    )

    preprocess_config = load_config(
        "configs/preprocessing.yaml"
    )["preprocessing"]

    train_config = config["training"]
    model_config = config["model"]
    output_config = config["output"]

    category = (
        args.category
        or train_config["category"]
    )

    epochs = (
        args.epochs
        if args.epochs is not None
        else train_config["epochs"]
    )

    if epochs <= 0:
        raise ValueError("epochs must be positive")

    if preprocess_config["normalization"] != "zero_one":
        raise ValueError(
            "Autoencoder requires zero_one normalization"
        )

    if train_config["loss"] != "mse":
        raise ValueError("Only MSE is supported")

    if train_config["optimizer"] != "adam":
        raise ValueError("Only Adam is supported")

    set_seed(train_config["seed"])

    device = get_device(
        train_config["device"]
    )

    root = get_dataset_root(
        dataset_config
    )

    transform = ImagePreprocessor(
        image_size=preprocess_config["image_size"],
        normalization=preprocess_config["normalization"],
    )

    train_dataset = MVTecAD2Dataset(
        root=root,
        category=category,
        split="train",
        transform=transform,
    )

    val_dataset = MVTecAD2Dataset(
        root=root,
        category=category,
        split="validation",
        transform=transform,
    )

    loader_kwargs = {
        "batch_size": train_config["batch_size"],
        "num_workers": train_config["num_workers"],
        "pin_memory": device.type == "cuda",
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    model = ConvAutoencoder(
        input_channels=model_config["input_channels"],
        latent_channels=model_config["latent_channels"],
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"],
    )

    early_config = train_config["early_stopping"]

    early_stopping = EarlyStopping(
        patience=early_config["patience"],
        min_delta=early_config["min_delta"],
    )

    run_name = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    checkpoint_dir = (
        Path(output_config["checkpoint_dir"])
        / category
        / run_name
    )

    tensorboard_dir = (
        Path(output_config["tensorboard_dir"])
        / category
        / run_name
    )

    history_dir = (
        Path(output_config["history_dir"])
        / category
        / run_name
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = SummaryWriter(
        log_dir=str(tensorboard_dir)
    )

    best_val_loss = float("inf")
    best_epoch = 0

    history_path = history_dir / "history.csv"

    print("Category:", category)
    print("Device:", device)
    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Epochs:", epochs)
    print("Batch size:", train_config["batch_size"])
    print("Run:", run_name)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:

        with history_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            csv_writer = csv.writer(file)

            csv_writer.writerow([
                "epoch",
                "train_loss",
                "val_loss",
                "learning_rate",
            ])

            for epoch in range(1, epochs + 1):

                train_loss = train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device,
                )

                val_loss = validate(
                    model,
                    val_loader,
                    criterion,
                    device,
                )

                learning_rate = (
                    optimizer.param_groups[0]["lr"]
                )

                writer.add_scalars(
                    "Loss",
                    {
                        "train": train_loss,
                        "validation": val_loss,
                    },
                    epoch,
                )

                writer.add_scalar(
                    "LearningRate",
                    learning_rate,
                    epoch,
                )

                csv_writer.writerow([
                    epoch,
                    train_loss,
                    val_loss,
                    learning_rate,
                ])

                file.flush()

                print(
                    f"Epoch {epoch:02d}/{epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_loss:.6f}"
                )

                checkpoint = {
                    "epoch": epoch,
                    "category": category,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "model_config": model_config,
                    "training_config": {
                        **train_config,
                        "category": category,
                        "epochs": epochs,
                    },
                    "preprocessing_config": preprocess_config,
                }

                torch.save(
                    checkpoint,
                    checkpoint_dir / "last.pt",
                )

                if val_loss < best_val_loss:

                    best_val_loss = val_loss
                    best_epoch = epoch

                    torch.save(
                        checkpoint,
                        checkpoint_dir / "best.pt",
                    )

                    print("Best checkpoint saved")

                if epoch == 1 or epoch % 5 == 0:

                    log_reconstructions(
                        model,
                        val_loader,
                        writer,
                        device,
                        epoch,
                    )

                if early_config["enabled"]:

                    should_stop = early_stopping.step(
                        val_loss
                    )

                    if should_stop:

                        print("Early stopping triggered")
                        break

    finally:

        writer.close()

    print("\nTraining completed")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)

    print(
        "Best checkpoint:",
        checkpoint_dir / "best.pt",
    )

    print("History:", history_path)

    if device.type == "cuda":

        print(
            "Peak allocated GPU memory:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**2,
                2,
            ),
            "MiB",
        )


if __name__ == "__main__":
    main()
