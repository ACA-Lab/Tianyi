"""Generate 256 × 256 microscopy images with DDPM Iris on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    from tianyi.models.unconditional_ddpm import run_cli

    set_precision()
    torch.backends.cudnn.allow_tf32 = True
    config = Path(__file__).resolve().parents[3] / "models/ddpm_iris_256/config.json"
    with torch.inference_mode():
        run_cli(config, device="mlu:0")


if __name__ == "__main__":
    main()
