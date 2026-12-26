"""Run Waifu Diffusion 1.5 Beta 3 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_sd_pipeline(config, device="mlu:0", requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "wd_1_5_beta3" / "config.json", __doc__)
