"""Generate images with the Dark Fantasy Illustration v2 LoRA on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.nerijs_flux_dark_fantasy import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
