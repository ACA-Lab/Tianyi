"""Dress a person using separate top and bottom references."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load
from tianyi.platforms.Ascend_910B.noise import klein_latents


def try_on(pipe, request, sampling):
    latents = klein_latents(
        request["seed"], width=sampling["width"], height=sampling["height"]
    )
    edit_pair(pipe, request, {**sampling, "latents": latents}, generator_device="npu:0")


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/klein_virtual_tryon/config.json"
    )
    run_cli(partial(load, loader=load_pipeline), try_on, config, __doc__, image_count=3)
