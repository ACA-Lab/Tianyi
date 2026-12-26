"""Generate 256 × 256 histology patches with WSI Generator on MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    from tianyi.models.wsi_generator.infer import main

    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    main("mlu:0")
