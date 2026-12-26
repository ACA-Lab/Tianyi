"""Run FLUX.2 Klein Base 4B FP8 image editing on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.flux2_klein_base_4b_fp8_edit.infer",
        run_name="__main__",
        alter_sys=True,
    )
