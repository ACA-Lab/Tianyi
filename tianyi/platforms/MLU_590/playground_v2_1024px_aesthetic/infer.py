"""Generate images with Playground v2 1024px Aesthetic on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers import EulerAncestralDiscreteScheduler

    from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, scheduler=EulerAncestralDiscreteScheduler, upcast_vae=True)
    use_fp16_group_norm(pipe.unet)
    return pipe


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(8)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/playground_v2_1024px_aesthetic/config.json"
    )
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
