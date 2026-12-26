"""Run FLUX.2 Klein Smart Character Swap on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    # The BF16 adapter does not need PEFT's CUDA bitsandbytes kernels.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module("tianyi.models.klein_smart_character_swap.infer", run_name="__main__")
