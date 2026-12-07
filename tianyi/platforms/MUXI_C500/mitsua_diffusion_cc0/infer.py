"""Generate images with Mitsua Diffusion CC0 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.mitsua_diffusion_cc0 import infer
from tianyi.platforms.MUXI_C500._clip_batch import duplicate_single_clip_input


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    duplicate_single_clip_input(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
