"""Run the Arcane LTXV workflow with the archived FP32 frequency operation."""

import math

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad


def frequency_grid(
    positional_embedding_theta, positional_embedding_max_pos_count, inner_dim, device
):
    exponents = torch.linspace(
        0,
        1,
        inner_dim // (2 * positional_embedding_max_pos_count),
        device=device,
        dtype=torch.float32,
    )
    # Run the FP32 power on CPU and return only the frequency table to MLU.
    return (positional_embedding_theta ** exponents.cpu()).to(device) * math.pi / 2


def prepare_ltx():
    from comfy.ldm.lightricks import model

    enable_reflection_pad()
    model.generate_freq_grid_pytorch = frequency_grid


if __name__ == "__main__":
    run(prepare_ltx, convolution_tf32=False)
