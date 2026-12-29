
import os
from pathlib import Path

import yaml


def load_config(config_path):

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def get_dataset_root(config):

    env_name = config["dataset"]["root_env"]

    root = os.environ.get(env_name)

    if not root:
        raise EnvironmentError(
            f"Environment variable {env_name} is not set."
        )

    root_path = Path(root).expanduser()

    if not root_path.is_dir():
        raise FileNotFoundError(root_path)

    return root_path
