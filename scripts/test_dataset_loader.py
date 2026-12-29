
import os

import torch

from torch.utils.data import DataLoader

from industrialinspect.datasets import MVTecAD2Dataset


def main():

    dataset_root = os.environ.get("MVTEC_AD2_ROOT")

    if not dataset_root:
        raise RuntimeError(
            "Please set MVTEC_AD2_ROOT environment variable."
        )

    category = "can"

    for split in ["train", "validation", "test_public"]:

        dataset = MVTecAD2Dataset(
            root=dataset_root,
            category=category,
            split=split,
        )

        print(f"\nSplit: {split}")
        print(f"Number of samples: {len(dataset)}")

        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )

        batch = next(iter(loader))

        print("Image shape:", batch["image"].shape)
        print("Mask shape:", batch["mask"].shape)
        print("Label:", batch["label"].item())
        print("Image min:", batch["image"].min().item())
        print("Image max:", batch["image"].max().item())

        print("Image tensor dtype:", batch["image"].dtype)
        print("Mask tensor dtype:", batch["mask"].dtype)

        print("GPU available:", torch.cuda.is_available())

        if split == "test_public":

            bad_index = next(
                i for i, sample in enumerate(dataset.samples)
                if sample["label"] == 1
            )

            bad_sample = dataset[bad_index]

            print("\nAnomalous sample:")
            print("Label:", bad_sample["label"].item())
            print("Image shape:", bad_sample["image"].shape)
            print("Mask shape:", bad_sample["mask"].shape)
            print(
                "Mask values:",
                torch.unique(bad_sample["mask"])
            )

    print("\nDataset Loader Test: SUCCESS")


if __name__ == "__main__":
    main()
