"""Run the LTX distilled INT4 workflow with A100 ancestral noise."""

import sys
from unittest.mock import patch

from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.comfy_z_image_server import run

from .operators import convolve, normalize


def draw_noise(seed, count, offset):
    values, offset = normal_noise(seed, count, offset)
    # Adding the zero mean also matches CUDA's sign for zero samples.
    values += 0.0
    return values, offset


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    install_sampler(draw_noise)


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    with patch.object(F, "conv3d", convolve), patch.object(F, "rms_norm", normalize):
        run(prepare, convolution_tf32=False)
