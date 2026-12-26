"""Dress a person from separate top and bottom photos on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora
import torch

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module(
        "tianyi.models.klein_virtual_tryon.infer", run_name="__main__", alter_sys=True
    )
