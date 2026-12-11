"""Generate a video with the Wan 1.3B epoch-14 transformer on MLU590."""

import sys
from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/wan_1_3b_exp_e14/config.json"


def load_pipeline(config):
    from diffusers.schedulers.scheduling_unipc_multistep_coefficients_mlu import (
        UniPCMultistepScheduler,
    )

    from tianyi.models.wan_1_3b_exp_e14.infer import load_pipeline as load_base

    set_precision()
    pipe = load_base(config)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    for package in ("deepspeed", "flash_attn", "transformer_engine", "xformers"):
        sys.modules[package] = None
    run_cli(
        load_pipeline,
        CONFIG,
        save_video=write_rounded_video,
        placement_override="resident",
        resident_device="mlu:0",
    )
