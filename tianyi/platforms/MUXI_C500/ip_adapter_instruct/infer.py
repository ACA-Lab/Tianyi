"""Run the SDXL IP-Adapter-Instruct SDK on MetaX C500."""

import sys
from runpy import run_module

if __name__ == "__main__":
    # The SDK uses PyTorch attention and runs without the image's newer PEFT.
    sys.modules.update(peft=None, flash_attn=None, xformers=None)

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_module("tianyi.models.ip_adapter_instruct.infer", run_name="__main__")
