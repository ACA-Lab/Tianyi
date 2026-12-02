"""Generate a 1024-pixel image conditioned on a MiDaS depth map."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.midas_depth import MidasDepth, generate
from tianyi.models.sdxl_controlnet import load_pipeline


def load_components(config):
    return load_pipeline(config), MidasDepth(config["depth_estimator"])


if __name__ == "__main__":
    run_cli(
        load_components,
        partial(generate, generator_device="cpu"),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
