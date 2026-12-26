"""Generate a 1024-pixel image conditioned on a MiDaS depth map."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.midas_depth import MidasDepth, generate
from tianyi.models.sdxl_controlnet import load_archive_pipeline

CONFIG = Path(__file__).with_name("config.json")


def load_components(config, *, device="cuda:0"):
    return load_archive_pipeline(config, device=device), MidasDepth(
        config["depth_estimator"], device=device
    )


if __name__ == "__main__":
    run_cli(
        load_components,
        partial(generate, generator_device="cpu"),
        CONFIG,
        __doc__,
    )
