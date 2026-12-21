"""Generate images with Krea 2 Raw and the A_J_Lee LoRA on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.krea_2_m87.infer import generate, load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
