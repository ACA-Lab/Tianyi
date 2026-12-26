"""Generate images with Waifu Diffusion 1.5 Beta 2 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline

    pipe = load_sd_pipeline(config, device="mlu:0", requires_safety_checker=False)
    use_fp16_group_norm(pipe.unet, dimensions=(3, 4))
    use_fp16_group_norm(pipe.vae, dimensions=(3, 4))
    return pipe


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils
    from transformers.utils import import_utils as transformers_imports

    import_utils._xformers_available = False
    transformers_imports._flash_attn_available = False
    transformers_imports._flash_attn_3_available = False
    set_precision()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    config = Path(__file__).resolve().parents[3] / "models/wd_1_5_beta2/config.json"
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
