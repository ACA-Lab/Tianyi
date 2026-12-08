"""Run MAR-Base with the KL-16 decoder on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.mar_base.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main(device="mlu")
