"""Generate 64×64 paintings with ArtGAN on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.artgan.infer import main

if __name__ == "__main__":
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    main("mlu:0")
