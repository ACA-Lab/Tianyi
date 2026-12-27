"""Generate images with SomethingV2."""

from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    scheduler = DDIMScheduler.from_config(config["scheduler"])
    return load_stable_diffusion(
        config, device=device, scheduler=scheduler, upcast_vae=True
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
