"""Generate images with Counterfeit v3.0."""

from functools import partial
from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(
            load_embedded_single_file,
            scheduler_class=PNDMScheduler,
            upcast_vae=False,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
