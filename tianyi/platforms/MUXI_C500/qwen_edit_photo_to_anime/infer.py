"""Run Qwen Photo to Anime on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.qwen_edit_photo_to_anime.infer",
        run_name="__main__",
        alter_sys=True,
    )
