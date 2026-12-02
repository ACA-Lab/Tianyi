"""Generate images with Replicant Test01."""

from functools import partial
from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_embedded_single_file, scheduler_class=PNDMScheduler),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
