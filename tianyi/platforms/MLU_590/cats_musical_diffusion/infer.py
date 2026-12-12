"""Generate images with Cats Musical Diffusion on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd_initial_noise import generate_with_cuda_noise

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/cats_musical_diffusion/config.json"
)


def main():
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None

    from tianyi.models.cats_musical_diffusion.infer import load_pipeline

    torch.set_num_threads(4)
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        CONFIG,
        __doc__,
        generate=generate_with_cuda_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
