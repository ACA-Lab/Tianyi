"""Generate voxel art with the accepted MetaX C500 UNet convolution path."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.models.voxel_art_diffusion import infer
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_sd15_convolutions


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = load_sd_pipeline(config)
    use_fp32_sd15_convolutions(pipe.unet)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
