"""Generate a Latin font atlas with Ref2Font V3 on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for module in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    from peft.tuners.lora import model as lora

    from tianyi.models.ref2font_v3.infer import main

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    main(offload_device="mlu:0")
