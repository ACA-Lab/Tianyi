"""Generate images with HighRiseMixV2 on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_single_file(config)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    return pipe


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
