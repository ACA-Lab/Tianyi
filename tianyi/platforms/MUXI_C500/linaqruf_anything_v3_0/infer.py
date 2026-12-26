"""Generate anime-style images with the Linaqruf Anything v3.0 checkpoint."""

from functools import partial
from pathlib import Path

import torch
from diffusers import PNDMScheduler

from tianyi.models.linaqruf_anything_v3_0 import infer
from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        partial(load_single_file, scheduler_class=PNDMScheduler),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
