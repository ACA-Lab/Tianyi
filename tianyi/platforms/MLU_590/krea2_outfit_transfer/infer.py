"""Run Krea 2 Outfit Transfer on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo import download_turbo
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/krea2_outfit_transfer/config.json"
)


def main():
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.krea2_outfit_transfer.infer import edit, load_pipeline

    def load(config):
        torch.mlu.set_device(0)
        set_precision()
        return load_pipeline(config, device="mlu:0", base=download_turbo())

    run_cli(load, edit, CONFIG, __doc__, image_count=2)


if __name__ == "__main__":
    main()
