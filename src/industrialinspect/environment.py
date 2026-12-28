
import platform
import sys

import cv2
import numpy as np
import torch


def check_environment():

    print("=" * 50)
    print("IndustrialInspect AI - Environment Check")
    print("=" * 50)

    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")

    print(f"PyTorch: {torch.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")

    print(f"CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():

        print(f"GPU: {torch.cuda.get_device_name(0)}")

        print(
            f"VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    print("=" * 50)


if __name__ == "__main__":
    check_environment()
