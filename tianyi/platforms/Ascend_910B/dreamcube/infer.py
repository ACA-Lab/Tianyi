"""Generate six RGB-D cubemap faces with DreamCube on Ascend 910B."""

import os

import torch

from tianyi.models.dreamcube import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"


def load_model():
    use_fp32()
    return infer.load_model("npu:0")


def generate(pipe, front, depth, prompts):
    # Only the DDIM latent has a fixed seed. The VAE samples from the device RNG.
    latents = draw_noise(
        (6, 8, 64, 64),
        generator=torch.Generator().manual_seed(infer.SEED),
        device=pipe.device,
        dtype=torch.float32,
    )
    return infer.generate(pipe, front, depth, prompts, latents=latents)


if __name__ == "__main__":
    infer.main(load_model, generate)
