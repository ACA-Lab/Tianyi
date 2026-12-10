"""Animate an image with CogVideoX-5B on MetaX C500."""

import os
from pathlib import Path

import torch

from tianyi.models.thudm_cogvideox_5b_i2v import infer as reference
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        image_conditioned=True,
    )
