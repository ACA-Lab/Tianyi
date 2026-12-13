"""Fill the green border of an image with Klein 4B Outpaint LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_outpaint_lora import infer

if __name__ == "__main__":
    torch.set_num_threads(8)
    run_cli(
        infer.load_prefixed_lora,
        partial(infer.edit, thumbnail=True),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
