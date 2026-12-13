"""Generate images with OpenNiji-V2 and its embedded text encoder."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_sd15_single_file, upcast_vae=False),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
