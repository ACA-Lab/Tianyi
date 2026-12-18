"""Match the A100 noise stream in both Sulphur sampling stages."""

import sys

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def draw_noise(seed, count, offset):
    noise, offset = normal_noise(seed, count, offset)
    # CUDA adds the zero mean before storing each draw, including signed zeros.
    noise += 0.0
    return noise, offset


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import (
        install_gguf_sampler,
        install_sampler,
    )

    install_gguf_sampler(draw_noise)
    install_sampler(draw_noise, name="sample_lcm")


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare, convolution_tf32=False)
