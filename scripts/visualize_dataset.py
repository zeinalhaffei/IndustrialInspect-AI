
import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


DATASET_ROOT = Path(
    os.environ["MVTEC_AD2_ROOT"]
)

OUTPUT_DIR = Path("docs/assets/dataset_samples")

CATEGORIES = [
    "can",
    "fabric",
    "fruit_jelly",
    "rice",
    "sheet_metal",
    "vial",
    "wallplugs",
    "walnuts",
]


def read_image(path, grayscale=False):

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR

    image = cv2.imread(str(path), flag)

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    if not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def create_overlay(image, mask):

    overlay = image.copy()

    anomaly = mask > 0

    red = np.zeros_like(image)
    red[:, :, 0] = 255

    overlay[anomaly] = (
        0.55 * image[anomaly] +
        0.45 * red[anomaly]
    ).astype(np.uint8)

    return overlay


def visualize_category(category_name):

    category_dir = DATASET_ROOT / category_name

    normal_dir = category_dir / "train" / "good"
    bad_dir = category_dir / "test_public" / "bad"
    mask_dir = category_dir / "test_public" / "ground_truth" / "bad"

    normal_images = sorted(normal_dir.glob("*.png"))
    bad_images = sorted(bad_dir.glob("*.png"))

    if not normal_images or not bad_images:
        raise RuntimeError(
            f"Missing images in category: {category_name}"
        )

    # Select one normal image
    normal_path = normal_images[0]

    # Select one defective image
    bad_path = bad_images[0]

    # Corresponding ground truth mask
    mask_path = mask_dir / f"{bad_path.stem}_mask.png"

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Ground truth mask not found: {mask_path}"
        )

    normal_image = read_image(normal_path)
    bad_image = read_image(bad_path)
    mask = read_image(mask_path, grayscale=True)

    # Verify image and mask dimensions
    if bad_image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Dimension mismatch in {category_name}: "
            f"Image={bad_image.shape[:2]}, "
            f"Mask={mask.shape[:2]}"
        )

    overlay = create_overlay(bad_image, mask)

    # Calculate defect statistics
    defect_pixels = np.count_nonzero(mask)
    total_pixels = mask.size

    defect_ratio = 100.0 * defect_pixels / total_pixels

    unique_mask_values = np.unique(mask)

    print(f"\nCategory: {category_name}")
    print(f"Normal image: {normal_path.name}")
    print(f"Defective image: {bad_path.name}")
    print(f"Mask: {mask_path.name}")
    print(f"Image dimensions: {bad_image.shape[1]}x{bad_image.shape[0]}")
    print(f"Mask dimensions: {mask.shape[1]}x{mask.shape[0]}")
    print(f"Mask unique values: {unique_mask_values}")
    print(f"Defect pixels: {defect_pixels}")
    print(f"Defect ratio: {defect_ratio:.4f}%")

    return [
        normal_image,
        bad_image,
        mask,
        overlay,
    ]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(CATEGORIES),
        4,
        figsize=(18, 30)
    )

    titles = [
        "Normal Image",
        "Defective Image",
        "Ground Truth Mask",
        "Defect Overlay",
    ]

    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=12)

    for row, category in enumerate(CATEGORIES):

        images = visualize_category(category)

        for col, image in enumerate(images):

            ax = axes[row, col]

            if col == 2:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(image)

            ax.set_axis_off()

        axes[row, 0].set_ylabel(
            category,
            fontsize=12,
            rotation=0,
            labelpad=65,
            va="center"
        )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "mvtec_ad2_overview.png"

    plt.savefig(
        output_path,
        dpi=120,
        bbox_inches="tight"
    )

    print("\n" + "=" * 55)
    print("Visualization completed successfully.")
    print(f"Saved to: {output_path}")
    print("=" * 55)

    plt.show()


if __name__ == "__main__":
    main()
