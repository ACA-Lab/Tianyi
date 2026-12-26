"""Run MKLAN XXX NSFW Pony on a CUDA GPU."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
