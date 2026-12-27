"""Reconstruct an OBJ mesh with CraftsMan v1.5 on Ascend 910B."""

import torch

from tianyi.models.craftsman import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_pipeline():
    use_fp32()
    torch.manual_seed(417)
    return infer.load_pipeline(device="npu:0")


if __name__ == "__main__":
    infer.main(loader=load_pipeline)
