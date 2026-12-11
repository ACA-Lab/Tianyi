"""Generate images with the SDXL base linked by Apple's Core ML release."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sdxl_initial_noise import generate_with_cuda_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/apple_sdxl_base_cuda/config.json"


def load_pipeline(config):
    from diffusers.utils import import_utils

    from tianyi.models.apple_sdxl_base_cuda.infer import load_pipeline as load_sdxl

    import_utils._xformers_available = False
    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    pipe = load_sdxl(config, device="mlu:0")
    if pipe.watermark is None:
        raise RuntimeError("The SDXL invisible watermarker is unavailable")
    use_fp16_group_norm(pipe.unet, dimensions=(3, 4))
    use_fp16_group_norm(pipe.vae, dimensions=(3, 4))
    return pipe


def main():
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_with_cuda_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
