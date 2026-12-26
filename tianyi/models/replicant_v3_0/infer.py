"""Generate images with Replicant v3.0."""

from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file, use_cpu_text
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_embedded_single_file(
        config, scheduler_class=PNDMScheduler, upcast_vae=True
    )
    return use_cpu_text(pipe)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
