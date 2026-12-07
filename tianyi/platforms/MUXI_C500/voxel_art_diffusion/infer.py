"""Generate voxel art with the accepted MetaX C500 UNet convolution path."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.models.voxel_art_diffusion import infer
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_conv2d

FP32_CONVOLUTIONS = (
    "conv_out",
    "down_blocks.1.downsamplers.0.conv",
    "down_blocks.2.downsamplers.0.conv",
    "down_blocks.2.resnets.0.conv1",
    "down_blocks.2.resnets.0.conv2",
    "down_blocks.2.resnets.1.conv1",
    "down_blocks.2.resnets.1.conv2",
    "down_blocks.3.resnets.0.conv1",
    "down_blocks.3.resnets.0.conv2",
    "down_blocks.3.resnets.1.conv1",
    "down_blocks.3.resnets.1.conv2",
    "mid_block.resnets.0.conv1",
    "mid_block.resnets.0.conv2",
    "mid_block.resnets.1.conv1",
    "mid_block.resnets.1.conv2",
    "up_blocks.0.resnets.0.conv1",
    "up_blocks.0.resnets.0.conv2",
    "up_blocks.0.resnets.1.conv1",
    "up_blocks.0.resnets.1.conv2",
    "up_blocks.0.resnets.2.conv1",
    "up_blocks.0.resnets.2.conv2",
    "up_blocks.0.upsamplers.0.conv",
    "up_blocks.1.resnets.0.conv1",
    "up_blocks.1.resnets.0.conv2",
    "up_blocks.1.resnets.1.conv1",
    "up_blocks.1.resnets.1.conv2",
    "up_blocks.1.resnets.2.conv1",
    "up_blocks.1.resnets.2.conv2",
)


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = load_sd_pipeline(config)
    for name in FP32_CONVOLUTIONS:
        use_fp32_conv2d(pipe.unet.get_submodule(name))
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
