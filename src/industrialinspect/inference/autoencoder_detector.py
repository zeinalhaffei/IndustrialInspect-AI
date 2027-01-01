
import math

import torch

from industrialinspect.models import (
    ConvAutoencoder,
)

from industrialinspect.training.utils import (
    get_device,
)


class AutoencoderDetector:

    def __init__(
        self,
        checkpoint_path,
        device="auto",
        score_method="topk",
        topk_ratio=0.01,
    ):

        self.device = get_device(device)

        if score_method not in {
            "mean", "max", "topk"
        }:
            raise ValueError(
                f"Invalid score method: {score_method}"
            )

        if not 0 < topk_ratio <= 1:
            raise ValueError(
                "topk_ratio must be in (0, 1]"
            )

        self.score_method = score_method
        self.topk_ratio = topk_ratio

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        model_config = checkpoint["model_config"]

        self.preprocessing_config = (
            checkpoint["preprocessing_config"]
        )

        self.category = checkpoint["category"]
        self.epoch = checkpoint["epoch"]

        self.model = ConvAutoencoder(
            input_channels=model_config["input_channels"],
            latent_channels=model_config["latent_channels"],
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

    def compute_anomaly_map(
        self,
        images,
        reconstructions,
    ):

        error = torch.abs(
            images - reconstructions
        )

        anomaly_map = error.mean(
            dim=1,
            keepdim=True,
        )

        return anomaly_map

    def compute_anomaly_score(
        self,
        anomaly_map,
    ):

        flattened = anomaly_map.flatten(
            start_dim=1
        )

        if self.score_method == "mean":

            return flattened.mean(dim=1)

        if self.score_method == "max":

            return flattened.max(dim=1).values

        num_pixels = flattened.shape[1]

        k = max(
            1,
            math.ceil(
                num_pixels * self.topk_ratio
            ),
        )

        top_values = torch.topk(
            flattened,
            k=k,
            dim=1,
        ).values

        return top_values.mean(dim=1)

    @torch.inference_mode()
    def predict(self, images):

        if images.ndim == 3:
            images = images.unsqueeze(0)

        images = images.to(self.device)

        reconstructions = self.model(images)

        anomaly_maps = self.compute_anomaly_map(
            images,
            reconstructions,
        )

        anomaly_scores = self.compute_anomaly_score(
            anomaly_maps
        )

        return {
            "images": images,
            "reconstructions": reconstructions,
            "anomaly_maps": anomaly_maps,
            "anomaly_scores": anomaly_scores,
        }
