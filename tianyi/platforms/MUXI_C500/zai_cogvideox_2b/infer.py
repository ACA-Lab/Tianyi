"""Generate CogVideoX-2B clips on MetaX C500."""

from runpy import run_module

import torch

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_module("tianyi.models.zai_cogvideox_2b.infer", run_name="__main__")
