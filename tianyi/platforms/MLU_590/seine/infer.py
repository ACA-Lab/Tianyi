"""Run SEINE's first-frame DDPM sampler on MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401

if __name__ == "__main__":
    sys.modules["torchao"] = None
    sys.modules["xformers"] = None
    from tianyi.models.seine.infer import main

    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    main()
