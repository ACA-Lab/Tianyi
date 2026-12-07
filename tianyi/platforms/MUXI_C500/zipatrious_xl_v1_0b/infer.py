"""Generate images with Zipatrious XL v1.0b on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.zipatrious_xl_v1_0b import infer
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_conv2d

_FP32_CONVOLUTIONS = (
    "down_blocks.1.downsamplers.0.conv",
    "down_blocks.2.resnets.0.conv1",
    "down_blocks.2.resnets.0.conv2",
    "down_blocks.2.resnets.1.conv1",
    "down_blocks.2.resnets.1.conv2",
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
    "conv_out",
)


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    for name in _FP32_CONVOLUTIONS:
        use_fp32_conv2d(pipe.unet.get_submodule(name))
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
