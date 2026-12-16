"""Generate images with Rae Diffusion XL v2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/rae_diffusion_xl_v2/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch

    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
    from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.set_num_threads(4)
    pipe = load_sdxl(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
