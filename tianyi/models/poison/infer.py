"""Generate images with Fansy's Poison checkpoint."""

from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, upcast_vae=False
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
