"""Run HighRiseMixV2 on MLU590."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion import generate


def load_pipeline(config):
    torch.backends.mlu.matmul.allow_tf32 = False
    scheduler = {
        "beta_start": 0.00085,
        "beta_end": 0.012,
        "beta_schedule": "scaled_linear",
        "clip_sample": False,
        "set_alpha_to_one": False,
        "steps_offset": 1,
    }
    return load_single_file(
        {**config, "scheduler": scheduler},
        device="mlu:0",
        scheduler_class=DDIMScheduler,
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "highrise_mix" / "config.json",
        __doc__,
        generate=generate,
    )
