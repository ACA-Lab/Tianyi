"""Edit an image with FLUX.2 Klein 9B Consistency V2 LoRA on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora
import torch

if __name__ == "__main__":
    torch.set_num_threads(4)
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.klein_9b_consistency_lora.infer",
        run_name="__main__",
        alter_sys=True,
    )
