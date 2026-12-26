"""Generate images with RainierMix V2.5."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, device="cuda:0"):
    return load_sd15_single_file(
        config, scheduler_class=DDIMScheduler, upcast_vae=True, device=device
    )


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, CONFIG, __doc__)


if __name__ == "__main__":
    main()
