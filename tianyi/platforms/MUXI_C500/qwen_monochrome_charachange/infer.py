"""Run Monochrome Charachange with a source and a character reference on C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module("tianyi.models.qwen_monochrome_charachange.infer", run_name="__main__")
