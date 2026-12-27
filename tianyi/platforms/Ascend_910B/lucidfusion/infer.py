"""Predict four-view pointmaps with the LucidFusion UNet on Ascend 910B."""

from unittest.mock import patch

import torch
from diffusers.models import activations
from diffusers.models.autoencoders import vae

from tianyi.models.lucidfusion.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def posterior_noise(shape, *, device, dtype, generator=None):
    return PhiloxNoise(torch.initial_seed())(shape, device=device, dtype=dtype)


if __name__ == "__main__":
    use_fp32()
    # The fused NPU GEGLU uses an approximation to GELU.
    with (
        patch.object(activations, "is_torch_npu_available", return_value=False),
        patch.object(vae, "randn_tensor", posterior_noise),
    ):
        main(device="npu:0")
