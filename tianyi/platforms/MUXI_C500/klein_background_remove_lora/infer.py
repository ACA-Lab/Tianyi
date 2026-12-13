"""Remove the background of an image with Klein 4B Background Remove LoRA on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_background_remove_lora import infer

if __name__ == "__main__":
    torch.set_num_threads(8)
    run_cli(
        infer.load_prefixed_lora,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
