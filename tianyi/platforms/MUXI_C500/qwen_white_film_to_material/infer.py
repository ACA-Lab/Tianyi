"""Run Qwen White Film to Material on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.qwen_white_film_to_material.infer",
        run_name="__main__",
        alter_sys=True,
    )
