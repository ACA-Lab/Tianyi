"""Generate images with Grapefruit V3.1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/grapefruit_v3_1/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401
    from diffusers import DDIMScheduler

    from tianyi.models.stable_diffusion import load_embedded_single_file

    torch.set_num_threads(4)
    return load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
