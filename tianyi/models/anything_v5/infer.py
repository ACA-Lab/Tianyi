"""Generate images with Anything v5."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    scheduler = PNDMScheduler.from_config(config["scheduler"])
    return load_stable_diffusion(
        config, device=device, scheduler=scheduler, upcast_vae=True
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
