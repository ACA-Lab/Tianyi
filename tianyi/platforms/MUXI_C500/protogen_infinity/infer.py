"""Generate images with Protogen Infinity on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.protogen_infinity import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._sd15_downsample import use_fp32_downsample


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    use_fp32_downsample(pipe.unet)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
