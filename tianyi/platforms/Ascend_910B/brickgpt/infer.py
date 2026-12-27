"""Generate BrickGPT structures on Ascend 910B."""

from functools import partial

import torch
import torch_npu  # noqa: F401

from tianyi.models.brickgpt import infer


def load_model():
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    return infer.load_model(device="npu")


generate = partial(infer.generate, seed_device=torch.npu.manual_seed)


if __name__ == "__main__":
    infer.main(load_model=load_model, generate=generate)
