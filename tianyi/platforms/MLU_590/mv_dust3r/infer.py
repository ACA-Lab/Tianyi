"""Infer scene point maps with MV-DUSt3R on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.mv_dust3r.infer import main


def set_precision():
    torch.backends.mlu.matmul.allow_tf32 = True


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
