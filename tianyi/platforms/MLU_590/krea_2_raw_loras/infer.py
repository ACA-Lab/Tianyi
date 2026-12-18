"""Generate images with the A_J_Lee LoRA on Krea 2 Raw and MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["deepspeed"] = None
    sys.modules["xformers"] = None
    sys.modules["transformer_engine"] = None
    from tianyi.models.krea_2_raw_loras.infer import generate, load_pipeline

    set_precision()
    torch.set_num_threads(4)
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, device="mlu"),
        models / "krea_2_raw_loras/config.json",
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
