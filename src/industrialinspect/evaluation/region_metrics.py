
import cv2
import numpy as np


class AUPROAccumulator:

    def __init__(self, num_bins=65536):

        if num_bins < 2:
            raise ValueError("Invalid num_bins")

        self.num_bins = num_bins

        self.normal_hist = np.zeros(
            num_bins,
            dtype=np.int64,
        )

        self.region_hist = np.zeros(
            num_bins,
            dtype=np.float64,
        )

        self.num_regions = 0

    def update(self, anomaly_map, mask):

        scores = np.asarray(
            anomaly_map,
            dtype=np.float32,
        )

        mask = (
            np.asarray(mask) > 0
        ).astype(np.uint8)

        if scores.shape != mask.shape:
            raise ValueError("Shape mismatch")

        if not np.isfinite(scores).all():
            raise ValueError("Invalid scores")

        if scores.min() < 0 or scores.max() > 1:
            raise ValueError("Scores must be in [0, 1]")

        indices = np.floor(
            scores * (self.num_bins - 1)
        ).astype(np.int32)

        # Background pixels
        self.normal_hist += np.bincount(
            indices[mask == 0],
            minlength=self.num_bins,
        )

        # Extract connected defect regions
        num_labels, components = (
            cv2.connectedComponents(
                mask,
                connectivity=8,
            )
        )

        for region_id in range(1, num_labels):

            region_indices = indices[
                components == region_id
            ]

            region_size = region_indices.size

            if region_size == 0:
                continue

            hist = np.bincount(
                region_indices,
                minlength=self.num_bins,
            )

            # Equal weight for each region
            self.region_hist += (
                hist / region_size
            )

            self.num_regions += 1

    def compute_curve(self):

        total_normal = self.normal_hist.sum()

        if total_normal == 0:
            raise ValueError("No normal pixels")

        if self.num_regions == 0:
            raise ValueError("No defect regions")

        fpr = np.cumsum(
            self.normal_hist[::-1]
        ) / total_normal

        pro = np.cumsum(
            self.region_hist[::-1]
        ) / self.num_regions

        fpr = np.concatenate(
            ([0.0], fpr)
        )

        pro = np.concatenate(
            ([0.0], pro)
        )

        return fpr, pro

    def compute(self, max_fpr=0.05):

        if not 0 < max_fpr <= 1:
            raise ValueError("Invalid max_fpr")

        fpr, pro = self.compute_curve()

        end = np.searchsorted(
            fpr,
            max_fpr,
            side="right",
        )

        x = fpr[:end]
        y = pro[:end]

        if x[-1] < max_fpr:

            boundary_pro = np.interp(
                max_fpr,
                fpr[end - 1:end + 1],
                pro[end - 1:end + 1],
            )

            x = np.append(x, max_fpr)
            y = np.append(y, boundary_pro)

        area = np.trapezoid(y, x)

        return float(
            np.clip(area / max_fpr, 0, 1)
        )
