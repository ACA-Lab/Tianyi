"""Reconstruct a vertex-colored mesh with Hunyuan3D-1 on Ascend 910B."""

import os
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler
from mvd import hunyuan3d_mvd_std_pipeline as mvd

from tianyi.models.hunyuan3d_1 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def reconstruct(model, image_path, output, seed=42, steps=50):
    # The view latents, VAE samples and Euler steps share one stream per object.
    noise = PhiloxNoise(seed)

    def draw(shape, *, generator=None, device, dtype):
        return noise(shape, device=device, dtype=dtype)

    with (
        patch.object(mvd, "randn_tensor", draw),
        patch.object(vae, "randn_tensor", draw),
        patch.object(euler, "randn_tensor", draw),
    ):
        return infer.reconstruct(model, image_path, output, seed, steps)


def run(main):
    use_fp32()
    os.environ.setdefault("U2NET_HOME", str(Path(torch.hub.get_dir()).parent / "u2net"))
    main(device="npu:0", generate=reconstruct)


if __name__ == "__main__":
    run(infer.main)
