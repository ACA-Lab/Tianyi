"""Generate images with CogView4 6B on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None

    from diffusers import utils

    utils.import_utils._peft_available = False
    utils.import_utils._xformers_available = False
    utils.USE_PEFT_BACKEND = False

    from tianyi.models.cogview4_6b.infer import load_pipeline

    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/cogview4_6b/config.json"
    run_cli(partial(load_pipeline, device="mlu:0"), config, __doc__)


if __name__ == "__main__":
    main()
