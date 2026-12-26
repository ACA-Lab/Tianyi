"""Reproduce the seven FP32 noise draws in the Cakeify Euler ancestral sampler."""

import math

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair


def draw_noise(seed, count, counter):
    # The joint audio and video latent spans the first two lanes of an A100 grid.
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    x, y = philox_pair(seed, counter, threads)
    scale = 2**-32
    turn = math.tau * scale
    uniform = torch.from_numpy(x.astype("float32")) * scale + scale / 2
    angle = torch.from_numpy(y.astype("float32")) * turn + turn / 2
    radius = (-2 * uniform.log()).sqrt()
    noise = torch.cat((angle.sin() * radius, angle.cos() * radius))
    # The original sampler adds a zero mean, which also clears negative zeros.
    return (noise[:count] + 0.0).numpy(), counter + 1


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    install_sampler(draw_noise)


if __name__ == "__main__":
    run(prepare)
