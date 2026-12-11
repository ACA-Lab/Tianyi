"""Generate images with the Stable Diffusion 1.4 weights linked by Apple."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd_initial_noise import generate_with_cuda_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/apple_sd14_cuda/config.json"


def main():
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None

    from diffusers.utils import import_utils

    from tianyi.models.apple_sd14_cuda.infer import load_pipeline

    import_utils._xformers_available = False
    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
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
