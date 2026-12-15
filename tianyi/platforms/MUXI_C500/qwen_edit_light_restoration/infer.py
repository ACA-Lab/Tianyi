"""Run Qwen Light Restoration V2 on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.qwen_edit_light_restoration.infer",
        run_name="__main__",
        alter_sys=True,
    )
