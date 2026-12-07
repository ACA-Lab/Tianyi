"""Generate knitted-style images with Woolitize on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.woolitize import infer
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_sd15_convolutions


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    use_fp32_sd15_convolutions(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
