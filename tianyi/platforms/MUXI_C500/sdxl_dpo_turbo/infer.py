"""Generate images with SDXL DPO Turbo on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
