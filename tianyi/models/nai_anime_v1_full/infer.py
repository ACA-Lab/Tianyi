"""Generate images with NAI Anime v1 Full."""

from pathlib import Path

import torch

from tianyi.models.nai_anime import load_pipeline as load_nai_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    return load_nai_pipeline(config)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
