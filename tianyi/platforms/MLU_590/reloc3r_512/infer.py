"""Run Reloc3r-512 on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.reloc3r_512.infer import main


def set_precision():
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
