"""Continue a road video with Terra v2 on Ascend 910B."""

import torch
import torch_npu  # noqa: F401

from tianyi.models.terra.infer import main


def run(entrypoint):
    torch.npu.set_device(0)
    entrypoint(device="npu")


if __name__ == "__main__":
    run(main)
