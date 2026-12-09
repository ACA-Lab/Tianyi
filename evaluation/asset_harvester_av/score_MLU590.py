"""Score the three held-out Asset Harvester views on MLU590."""

import torch
import torch_mlu  # noqa: F401

from .score import main

if __name__ == "__main__":
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main(device="mlu")
