"""Generate images with Frosting Lane FLUX on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    # The BF16 adapter uses dense projections on MACA.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
