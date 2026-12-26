"""Generate images with TensorArt's SD3.5 Large TurboX on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/sd35_large_turbox/config.json"


def load_mlu_pipeline(config):
    # Use T5's native layer norm so its output follows the weight dtype.
    for module in ("apex.normalization", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    from tianyi.models.sd35_large_turbox.infer import load_pipeline

    torch.set_num_threads(4)
    set_precision()
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
