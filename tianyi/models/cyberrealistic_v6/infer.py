"""Generate images with the validated CyberRealistic V6 checkpoint."""

from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    return load_single_file(config, device=device, scheduler_class=PNDMScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
