"""Generate an image with the Namsan Tower FLUX LoRA on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.ntower import infer

if __name__ == "__main__":
    # The BF16 adapter uses dense layers. Skip PEFT's bitsandbytes probes on MACA.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
