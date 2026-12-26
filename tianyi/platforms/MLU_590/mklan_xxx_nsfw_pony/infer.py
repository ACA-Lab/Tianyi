"""Generate images with MKLAN XXX NSFW Pony on MLU590."""

import sys

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, scheduler=None, upcast_vae=False)
    use_fp16_group_norm(pipe.unet)
    return pipe


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    from tianyi.platforms.MLU_590.stable_diffusion_xl import MODELS

    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(8)
    run_cli(load_pipeline, MODELS / "mklan_xxx_nsfw_pony/config.json", __doc__)


if __name__ == "__main__":
    main()
