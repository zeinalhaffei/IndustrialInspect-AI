
import torch

from torch.utils.data import DataLoader

from industrialinspect.config import (
    load_config,
    get_dataset_root,
)

from industrialinspect.datasets import MVTecAD2Dataset

from industrialinspect.preprocessing import (
    ImagePreprocessor,
)


def main():

    dataset_config = load_config(
        "configs/dataset.yaml"
    )

    config = load_config(
        "configs/preprocessing.yaml"
    )["preprocessing"]

    root = get_dataset_root(dataset_config)

    transform = ImagePreprocessor(
        image_size=config["image_size"],
        normalization=config["normalization"],
        mean=config["imagenet"]["mean"],
        std=config["imagenet"]["std"],
    )

    dataset = MVTecAD2Dataset(
        root=root,
        category="can",
        split="test_public",
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("Batch image shape:", batch["image"].shape)
    print("Batch mask shape:", batch["mask"].shape)

    print("Image min:", batch["image"].min().item())
    print("Image max:", batch["image"].max().item())

    print("Mask values:", torch.unique(batch["mask"]))

    # Inspect one defective image
    bad_index = next(
        i for i, sample in enumerate(dataset.samples)
        if sample["label"] == 1
    )

    original_dataset = MVTecAD2Dataset(
        root=root,
        category="can",
        split="test_public",
    )

    original = original_dataset[bad_index]
    resized = dataset[bad_index]

    print("\nAnomalous sample:")
    print("Original size:", original["image"].shape)
    print("Resized size:", resized["image"].shape)

    print(
        "Original defect pixels:",
        torch.count_nonzero(original["mask"]).item()
    )

    print(
        "Resized defect pixels:",
        torch.count_nonzero(resized["mask"]).item()
    )

    print(
        "Resized mask values:",
        torch.unique(resized["mask"])
    )

    print("\nPreprocessing test: SUCCESS")


if __name__ == "__main__":
    main()
