
from pathlib import Path

import cv2
import numpy as np
import torch

from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


class MVTecAD2Dataset(Dataset):

    def __init__(
        self,
        root,
        category,
        split="train",
        transform=None,
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.transform = transform

        self.category_dir = self.root / category

        if not self.category_dir.is_dir():
            raise FileNotFoundError(
                f"Category not found: {self.category_dir}"
            )

        if split not in {"train", "validation", "test_public"}:
            raise ValueError(f"Unsupported split: {split}")

        self.samples = []

        self._load_samples()

    def _get_images(self, directory):

        if not directory.is_dir():
            raise FileNotFoundError(directory)

        return sorted(
            path for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def _load_samples(self):

        split_dir = self.category_dir / self.split

        if self.split in {"train", "validation"}:

            good_dir = split_dir / "good"

            for image_path in self._get_images(good_dir):

                self.samples.append({
                    "image_path": image_path,
                    "mask_path": None,
                    "label": 0,
                })

        else:

            good_dir = split_dir / "good"
            bad_dir = split_dir / "bad"

            mask_dir = (
                split_dir / "ground_truth" / "bad"
            )

            for image_path in self._get_images(good_dir):

                self.samples.append({
                    "image_path": image_path,
                    "mask_path": None,
                    "label": 0,
                })

            for image_path in self._get_images(bad_dir):

                mask_path = (
                    mask_dir /
                    f"{image_path.stem}_mask.png"
                )

                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"Missing mask for: {image_path.name}"
                    )

                self.samples.append({
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "label": 1,
                })

        if not self.samples:
            raise RuntimeError(
                f"No samples found in {self.category}/{self.split}"
            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = sample["image_path"]
        mask_path = sample["mask_path"]
        label = sample["label"]

        # Read image using OpenCV
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        # BGR -> RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Read Ground Truth or create zero mask
        if mask_path is not None:

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if mask is None:
                raise RuntimeError(
                    f"Cannot read mask: {mask_path}"
                )

            if mask.shape != image.shape[:2]:
                raise ValueError(
                    f"Image-mask dimension mismatch: {image_path}"
                )

            mask = (mask > 0).astype(np.float32)

        else:

            mask = np.zeros(
                image.shape[:2],
                dtype=np.float32
            )

        # Convert image to CHW Tensor
        image = np.ascontiguousarray(
            image.transpose(2, 0, 1)
        )

        image_tensor = (
            torch.from_numpy(image).float() / 255.0
        )

        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(mask[None, :, :])
        )

        result = {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(
                label,
                dtype=torch.long
            ),
            "category": self.category,
            "image_path": str(image_path),
            "mask_path": (
                str(mask_path) if mask_path else ""
            ),
        }

        if self.transform is not None:
            result = self.transform(result)

        return result
