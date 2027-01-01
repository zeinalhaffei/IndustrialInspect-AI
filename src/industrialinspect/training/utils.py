
import random

import numpy as np
import torch


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name="auto"):

    if device_name == "auto":

        return torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(device_name)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

    return device


class EarlyStopping:

    def __init__(
        self,
        patience=7,
        min_delta=1e-6,
    ):

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss):

        if val_loss < self.best_loss - self.min_delta:

            self.best_loss = val_loss
            self.counter = 0

        else:

            self.counter += 1

        return self.counter >= self.patience
