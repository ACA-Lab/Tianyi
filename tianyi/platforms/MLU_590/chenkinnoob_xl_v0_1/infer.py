"""Generate images with ChenkinNoob XL v0.1 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/chenkinnoob_xl_v0_1/config.json"


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
