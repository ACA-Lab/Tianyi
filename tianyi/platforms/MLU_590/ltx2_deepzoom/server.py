"""Use the A100 Philox counter order for LTX-2 ancestral sampling."""

import sys

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def draw_noise(seed, count, counter):
    # Each 216064-element draw fits in one Philox round on A100.
    return normal_noise(seed, counter, count), counter + 1


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    install_sampler(draw_noise)


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare)
