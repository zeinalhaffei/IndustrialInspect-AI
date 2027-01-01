
import argparse
import time

import numpy as np
import torch

from industrialinspect.inference import (
    AutoencoderDetector,
)


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    detector = AutoencoderDetector(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    device = detector.device

    height, width = (
        detector.preprocessing_config[
            "image_size"
        ]
    )

    images = torch.rand(
        args.batch_size,
        3,
        height,
        width,
        device=device,
    )

    # Warm-up
    for _ in range(50):
        detector.predict(images)

    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    latencies = []

    for _ in range(args.iterations):

        synchronize(device)

        start = time.perf_counter()

        detector.predict(images)

        synchronize(device)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed)

    latencies = np.asarray(latencies)

    mean_latency = latencies.mean()

    fps = (
        args.batch_size * 1000
        / mean_latency
    )

    print("Device:", device)
    print("Batch size:", args.batch_size)
    print("Resolution:", (height, width))
    print("Iterations:", args.iterations)

    print(
        "Mean latency:",
        round(mean_latency, 4),
        "ms",
    )

    print(
        "Median latency:",
        round(np.median(latencies), 4),
        "ms",
    )

    print(
        "P95 latency:",
        round(np.percentile(latencies, 95), 4),
        "ms",
    )

    print("FPS:", round(fps, 2))

    if device.type == "cuda":

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(
            "Peak GPU memory:",
            round(memory, 2),
            "MiB",
        )


if __name__ == "__main__":
    main()
