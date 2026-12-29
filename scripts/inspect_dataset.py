
import os
from pathlib import Path
from collections import Counter

import cv2


DATASET_ROOT = Path(
    os.environ["MVTEC_AD2_ROOT"]
)

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}


def get_images(directory):
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset():

    print("=" * 70)
    print("IndustrialInspect AI - Dataset Exploration")
    print("=" * 70)

    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(DATASET_ROOT)

    total_files = 0
    total_masks = 0

    categories = sorted(
        p for p in DATASET_ROOT.iterdir()
        if p.is_dir()
    )

    for category in categories:

        print(f"\nCATEGORY: {category.name}")
        print("-" * 60)

        for split_dir in sorted(category.iterdir()):

            if not split_dir.is_dir():
                continue

            split = split_dir.name

            if split in {"train", "validation", "test_public"}:

                groups = sorted(
                    p for p in split_dir.iterdir()
                    if p.is_dir()
                )

            else:
                groups = [split_dir]

            for group in groups:

                label = (
                    group.name
                    if group != split_dir
                    else "all"
                )

                images = get_images(group)
                count = len(images)

                total_files += count

                if label == "ground_truth":
                    total_masks += count

                print(
                    f"{split:22} "
                    f"{label:15} "
                    f"{count:5} images"
                )

                if images:

                    sample = images[0]
                    image = cv2.imread(str(sample))

                    if image is not None:

                        h, w = image.shape[:2]

                        print(
                            f"    Sample: {sample.name} "
                            f"| Size: {w}x{h}"
                        )

                    else:
                        print(
                            f"    WARNING: Cannot read {sample}"
                        )

    print("\n" + "=" * 70)
    print(f"Categories: {len(categories)}")
    print(f"Total image files: {total_files}")
    print(f"Ground Truth masks: {total_masks}")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dataset()
