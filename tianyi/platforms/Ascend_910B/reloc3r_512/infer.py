"""Run Reloc3r-512 on Ascend 910B."""

import os
from functools import partial

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch

from tianyi.models.reloc3r_512 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

predict_pairs = partial(infer.predict_pairs, device="npu")


def load_model():
    use_fp32()
    torch.npu.matmul.allow_hf32 = True
    return infer.load_model(device="npu")


if __name__ == "__main__":
    infer.main(load_model, predict_pairs)
