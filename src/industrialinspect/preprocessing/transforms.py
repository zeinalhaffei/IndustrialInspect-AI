
import torch
import torch.nn.functional as F


class ImagePreprocessor:

    def __init__(
        self,
        image_size=(256, 256),
        normalization="zero_one",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ):

        self.image_size = tuple(image_size)
        self.normalization = normalization

        if normalization not in {
            "zero_one", "imagenet"
        }:
            raise ValueError(
                f"Unsupported normalization: {normalization}"
            )

        self.mean = torch.tensor(
            mean,
            dtype=torch.float32
        ).view(3, 1, 1)

        self.std = torch.tensor(
            std,
            dtype=torch.float32
        ).view(3, 1, 1)

    def resize_image(self, image):

        image = F.interpolate(
            image.unsqueeze(0),
            size=self.image_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

        return image.squeeze(0).clamp(0.0, 1.0)

    def resize_mask(self, mask):

        mask = F.interpolate(
            mask.unsqueeze(0),
            size=self.image_size,
            mode="nearest",
        )

        return mask.squeeze(0)

    def normalize_image(self, image):

        if self.normalization == "imagenet":

            mean = self.mean.to(image)
            std = self.std.to(image)

            image = (image - mean) / std

        return image

    def __call__(self, sample):

        sample = sample.copy()

        image = sample["image"]
        mask = sample["mask"]

        sample["original_size"] = tuple(
            image.shape[-2:]
        )

        image = self.resize_image(image)
        mask = self.resize_mask(mask)

        image = self.normalize_image(image)

        sample["image"] = image
        sample["mask"] = mask

        return sample
