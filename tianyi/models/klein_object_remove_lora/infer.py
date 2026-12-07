"""Edit an image with Klein 4B Object Remove LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.lora import edit, load_prefixed_lora
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_prefixed_lora, device="cuda:0"),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
