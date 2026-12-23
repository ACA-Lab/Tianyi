"""Generate images with Anything F222 Elysium from NUROISEA's Anything Mix."""

from functools import partial
from pathlib import Path

from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_sd15_single_file, scheduler_class=EulerDiscreteScheduler),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
