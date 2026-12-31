"""Animate an image with the two Wan2.2 Orbit Shot adapters on Ascend."""

from unittest.mock import patch

import torch
from diffusers.pipelines.wan import pipeline_wan_i2v

from tianyi.models.wan22_i2v_orbit_shot.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def cpu_generator(_device, seed):
    return torch.Generator("cpu").manual_seed(seed)


def latent_noise(shape, *, generator, device, dtype):
    noise = sfu_noise(shape, generator=generator, device="cpu", dtype=dtype)
    # The CUDA normal kernel adds the mean, turning negative zero into positive zero.
    return noise.add_(0.0).to(device)


if __name__ == "__main__":
    use_fp32()
    with patch.object(pipeline_wan_i2v, "randn_tensor", latent_noise):
        main(device="npu:0", generator_for=cpu_generator)
