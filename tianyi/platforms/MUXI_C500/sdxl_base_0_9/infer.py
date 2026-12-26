"""Generate images with Stable Diffusion XL Base 0.9 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.sdxl_base_0_9 import infer
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_downsample


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    use_fp32_downsample(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
