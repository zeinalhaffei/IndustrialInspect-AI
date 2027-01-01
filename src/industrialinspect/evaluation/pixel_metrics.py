
import numpy as np


class PixelMetricsAccumulator:

    def __init__(self, num_bins=65536):

        if num_bins < 2:
            raise ValueError(
                "num_bins must be at least 2"
            )

        self.num_bins = num_bins

        self.normal_hist = np.zeros(
            num_bins,
            dtype=np.int64,
        )

        self.anomaly_hist = np.zeros(
            num_bins,
            dtype=np.int64,
        )

    def update(self, anomaly_map, mask):

        anomaly_map = np.asarray(
            anomaly_map,
            dtype=np.float32,
        )

        mask = np.asarray(mask)

        if anomaly_map.shape != mask.shape:
            raise ValueError(
                "Anomaly map and mask shape mismatch"
            )

        if not np.isfinite(anomaly_map).all():
            raise ValueError(
                "Invalid anomaly map"
            )

        if (
            anomaly_map.min() < 0
            or anomaly_map.max() > 1
        ):
            raise ValueError(
                "Anomaly scores must be in [0, 1]"
            )

        scores = anomaly_map.ravel()

        labels = mask.ravel() > 0

        indices = np.floor(
            scores * (self.num_bins - 1)
        ).astype(np.int32)

        self.normal_hist += np.bincount(
            indices[~labels],
            minlength=self.num_bins,
        )

        self.anomaly_hist += np.bincount(
            indices[labels],
            minlength=self.num_bins,
        )

    def compute(self):

        total_normal = self.normal_hist.sum()

        total_anomaly = self.anomaly_hist.sum()

        if total_normal == 0 or total_anomaly == 0:
            raise ValueError(
                "Both pixel classes are required"
            )

        tp = np.cumsum(
            self.anomaly_hist[::-1]
        )

        fp = np.cumsum(
            self.normal_hist[::-1]
        )

        tpr = tp / total_anomaly

        fpr = fp / total_normal

        tpr = np.concatenate(
            ([0.0], tpr)
        )

        fpr = np.concatenate(
            ([0.0], fpr)
        )

        auroc = np.trapezoid(
            tpr,
            fpr,
        )

        precision = np.divide(
            tp,
            tp + fp,
            out=np.ones_like(
                tp,
                dtype=np.float64,
            ),
            where=(tp + fp) > 0,
        )

        recall = tp / total_anomaly

        recall_delta = np.diff(
            np.concatenate(
                ([0.0], recall)
            )
        )

        average_precision = np.sum(
            recall_delta * precision
        )

        return {
            "pixel_auroc": float(auroc),
            "pixel_average_precision": float(
                average_precision
            ),
            "normal_pixels": int(total_normal),
            "anomalous_pixels": int(total_anomaly),
            "anomaly_pixel_ratio": float(
                total_anomaly
                / (total_normal + total_anomaly)
            ),
            "num_bins": self.num_bins,
            "metric_method": "histogram_approximation",
        }
