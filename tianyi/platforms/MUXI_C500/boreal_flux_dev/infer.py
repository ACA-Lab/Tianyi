"""Generate an image with Boreal FLUX Dev v0.4 on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.boreal_flux_dev import infer

if __name__ == "__main__":
    # The BF16 transformer uses dense LoRA layers on MACA.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
