"""Run Depth Reference Fusion LoRA with FLUX.1 Kontext on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.depth_reference_fusion_kontext_lora.infer", run_name="__main__"
    )
