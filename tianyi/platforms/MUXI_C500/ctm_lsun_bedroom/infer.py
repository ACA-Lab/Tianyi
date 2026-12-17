"""Sample LSUN bedrooms with Sony CTM on MetaX C500."""

from unittest.mock import patch

import torch
from cm import nn, unet
from cm.random_util import DeterministicGenerator
from image_sample import karras_sample
from torch.nn import functional as F

from tianyi.models.ctm_lsun_bedroom import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from . import layers, rounding
from .attention import flash_attention


def noise(generator, *size, dtype=torch.float32, device="cpu"):
    # Advance the device RNG once, then match the A100 Box-Muller rounding.
    rng = generator.get_generator(device)
    draw = torch.randn(*size, generator=rng, device=device, dtype=dtype)
    values = normal(rng.initial_seed(), draw.numel())
    return torch.from_numpy(values).reshape_as(draw).to(draw)


def sample(*args, **kwargs):
    with (
        patch.object(F, "conv2d", layers.conv2d),
        patch.object(F, "linear", layers.linear),
        patch.object(F, "silu", rounding.silu),
        patch.object(nn.GroupNorm32, "forward", layers.group_norm),
        patch.object(unet, "timestep_embedding", rounding.timestep_embedding),
        patch.object(unet, "flash_attn_varlen_qkvpacked_func", flash_attention),
    ):
        return karras_sample(*args, **kwargs)


def main():
    with (
        patch.object(DeterministicGenerator, "randn", noise),
        patch.object(infer, "karras_sample", sample),
    ):
        infer.main()


if __name__ == "__main__":
    main()
