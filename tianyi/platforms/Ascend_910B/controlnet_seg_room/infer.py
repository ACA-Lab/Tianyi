"""Edit a room using its UperNet segmentation map."""

from functools import partial
from itertools import count
from pathlib import Path
from unittest.mock import patch

import stable_diffusion_controlnet_inpaint_img2img as pipeline
import torch
from diffusers.models import vae

from tianyi.models.controlnet_seg_room import infer
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def edit(models, request, sampling):
    offsets = count()

    def draw(shape, *, generator, device, dtype):
        values = normal_block(request["seed"], shape, next(offsets))
        return torch.from_numpy(values).to(device=device, dtype=dtype)

    with (
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline, "randn_tensor", draw),
    ):
        infer.edit(models, request, sampling, generator_device="cpu")


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(partial(infer.load_pipeline, device="npu:0"), edit, config, __doc__)
