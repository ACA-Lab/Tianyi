"""Generate images with the M3LT SDXL LoRA on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.sdxl_m3lt import infer

if __name__ == "__main__":
    # PEFT attaches the adapter to dense FP16 layers.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
