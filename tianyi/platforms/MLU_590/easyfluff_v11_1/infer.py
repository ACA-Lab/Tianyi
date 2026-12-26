"""Generate images with EasyFluff V11.1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/easyfluff_v11_1/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    from diffusers import DPMSolverMultistepScheduler

    from tianyi.models.stable_diffusion import load_sd15_single_file
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_sd15_single_file(
        config, scheduler_class=DPMSolverMultistepScheduler, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
