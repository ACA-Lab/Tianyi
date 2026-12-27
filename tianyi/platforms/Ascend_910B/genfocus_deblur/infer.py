"""Restore a photograph with Genfocus deblurNet on Ascend 910B."""

from functools import lru_cache
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.genfocus_deblur import infer
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def load_pipeline(config):
    pipe = infer.load_pipeline(config, device="npu:0")
    embed = pipe.transformer.pos_embed.forward

    # Compute the tile frequencies in FP64, which the NPU does not support.
    @lru_cache(maxsize=4)
    def rotary(ids):
        return tuple(value.to(ids.device) for value in embed(ids.cpu()))

    pipe.transformer.pos_embed.forward = rotary
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    # Initial latents and the VAE posterior share one Philox stream per photo.
    draws = count()

    def noise(shape, *, device, dtype, **kwargs):
        values = normal_block(request["seed"], shape, next(draws), fused_angle=True)
        return torch.from_numpy(values).to(dtype).to(device)

    with patch.object(torch, "randn", noise):
        infer.edit(pipe, request, sampling)


if __name__ == "__main__":
    use_fp32()
    run_cli(load_pipeline, edit, Path(infer.__file__).with_name("config.json"), __doc__)
