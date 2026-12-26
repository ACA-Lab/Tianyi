"""Generate an image from a caption and a surface-normal map."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.flux_surface_normals_controlnet.infer import (
    generate,
    load_normals_pipeline,
)
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import control_noise

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/flux_surface_normals_controlnet/config.json"
    )
    with control_noise():
        run_cli(
            partial(load_normals_pipeline, device="npu:0"),
            partial(generate, generator_device="npu:0"),
            config,
            __doc__,
        )
