"""Generate images with the BF16 Z-Anime pipeline on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_anime.infer import load_pipeline as load_checkpoint
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

CONFIG = Path(__file__).resolve().parents[3] / "models/z_anime/config.json"


def load_pipeline(config):
    torch.mlu.set_device(0)
    torch.set_num_threads(4)
    set_precision()
    install_complex_cpu()
    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
