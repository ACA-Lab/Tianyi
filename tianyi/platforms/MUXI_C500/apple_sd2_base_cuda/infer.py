"""Generate images with the Apple SD 2 Base CUDA checkpoint on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.apple_sd2_base_cuda import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._clip_attention import use_eager_clip


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_eager_clip(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
