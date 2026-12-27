"""Extract clothing from one photo with the FLUX.2 Klein tryoff LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_virtual_tryoff.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load
from tianyi.platforms.Ascend_910B.noise import klein_latents


def try_off(pipe, request, sampling):
    latents = klein_latents(
        request["seed"], width=sampling["width"], height=sampling["height"]
    )
    edit(pipe, request, {**sampling, "latents": latents}, generator_device="npu:0")


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/klein_virtual_tryoff/config.json"
    )
    run_cli(partial(load, loader=load_pipeline), try_off, config, __doc__)
