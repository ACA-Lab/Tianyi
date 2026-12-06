"""Generate an image with Xynon Experimental12b on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "xynon_experimental12b"
    run_cli(
        partial(load_sd15_single_file, device="mlu:0"),
        model / "config.json",
        __doc__,
    )
