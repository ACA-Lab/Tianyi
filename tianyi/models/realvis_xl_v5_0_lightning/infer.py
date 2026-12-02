"""Run RealVisXL v5.0 Lightning on a CUDA GPU."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion_xl import load_pipeline as load_xl_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    torch.backends.cuda.matmul.allow_tf32 = False
    return load_xl_pipeline(config, device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
