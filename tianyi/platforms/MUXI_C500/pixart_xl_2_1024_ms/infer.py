"""Generate images with PixArt-XL/2 1024 MS on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, PixArtAlphaPipeline

from tianyi.models.pixart import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        partial(
            load_pipeline,
            pipeline_class=PixArtAlphaPipeline,
            scheduler_class=DPMSolverMultistepScheduler,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
