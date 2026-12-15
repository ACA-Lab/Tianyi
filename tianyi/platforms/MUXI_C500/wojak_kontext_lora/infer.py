"""Run the Wojak adapter with FLUX.1 Kontext on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.wojak_kontext_lora import infer

if __name__ == "__main__":
    torch.backends.cudnn.enabled = False
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
