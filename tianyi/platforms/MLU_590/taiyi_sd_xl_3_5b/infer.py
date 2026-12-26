"""Generate images with Taiyi Stable Diffusion XL 3.5B on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli


def main():
    for backend in (
        "deepspeed",
        "transformer_engine",
        "xformers",
        "apex",
        "bitsandbytes",
    ):
        sys.modules[backend] = None

    from tianyi.models.stable_diffusion_xl import load_pipeline

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = Path(__file__).resolve().parents[3] / "models/taiyi_sd_xl_3_5b/config.json"
    run_cli(partial(load_pipeline, device="mlu:0"), config, __doc__)


if __name__ == "__main__":
    main()
