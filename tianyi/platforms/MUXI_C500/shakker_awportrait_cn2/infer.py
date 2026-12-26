"""Generate an image with AWPortraitCN2 on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.shakker_awportrait_cn2 import infer

if __name__ == "__main__":
    # The BF16 transformer uses dense LoRA layers on MACA.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
