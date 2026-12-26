"""Generate an image from a caption and the depth of a reference photo."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.flux_controlnet import load_pipeline
from tianyi.models.flux_depth_controlnet import generate
from tianyi.models.image_to_image import run_cli
from tianyi.models.jasper_flux_controlnet_depth.infer import load_controlnet
from tianyi.models.midas_depth import MidasDepth
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import control_noise


def load_components(config):
    pipe = load_pipeline(load_controlnet(config), device="npu:0")
    return pipe, MidasDepth(config["depth_estimator"], device="cpu")


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/jasper_flux_controlnet_depth/config.json"
    )
    with control_noise():
        run_cli(load_components, partial(generate, device="npu:0"), config, __doc__)
