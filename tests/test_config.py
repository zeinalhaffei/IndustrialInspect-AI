
from industrialinspect.config import (
    load_config,
    get_dataset_root,
)


def test_load_config():

    config = load_config("configs/dataset.yaml")

    assert config["dataset"]["name"] == "mvtec_ad_2"

    assert len(config["dataset"]["categories"]) == 8


def test_dataset_root():

    config = load_config("configs/dataset.yaml")

    root = get_dataset_root(config)

    assert root.is_dir()
    assert root.name == "mvtec_ad_2"
