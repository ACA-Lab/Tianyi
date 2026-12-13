"""Generate images with 7th Heaven Izumi Abyssdiff on MetaX C500."""

from runpy import run_module

import torch

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_module(
        "tianyi.models.seventh_heaven_izumi_abyssdiff.infer", run_name="__main__"
    )
