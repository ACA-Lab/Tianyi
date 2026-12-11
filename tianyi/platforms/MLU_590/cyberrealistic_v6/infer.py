"""Generate images with CyberRealistic V6 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.cyberrealistic_v6.infer import load_pipeline as load_v6
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    set_precision()
    torch.set_num_threads(8)
    return load_v6(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "cyberrealistic_v6/config.json", __doc__)
