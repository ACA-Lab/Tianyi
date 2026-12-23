"""Generate images with AB4.5 on MetaX C500."""

from functools import partial
from pathlib import Path

from diffusers import KDPM2AncestralDiscreteScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    load_pipeline = partial(
        load_single_file, scheduler_class=KDPM2AncestralDiscreteScheduler
    )
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
