"""Generate images with Waifu Diffusion v1.4 E1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/waifu_diffusion_v1_4/config.json"


def load_model(config):
    for module in ("apex", "bitsandbytes"):
        sys.modules[module] = None
    prepare_runtime()
    from tianyi.models.waifu_diffusion_v1_4.infer import load_pipeline

    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_model, CONFIG, __doc__)
