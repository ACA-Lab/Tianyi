"""Run FLUX Synthetic Anime on a CUDA GPU."""

from pathlib import Path

import torch

from tianyi.models.diffusion_lora import load_named_adapter
from tianyi.models.text_to_image import run_cli


def main():
    torch.set_num_threads(4)
    run_cli(load_named_adapter, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
