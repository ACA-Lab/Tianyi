"""Run LightningDiT XL/1 with the A100 class seeds and Euler schedule."""

import os

import torch

from tianyi.platforms.Ascend_910B.noise import normal_block


def initial_noise(shape, seed, device):
    return torch.from_numpy(normal_block(seed, shape, counter=0)).to(device)


if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    import torch_npu  # noqa: F401

    from tianyi.models.lightningdit_xl_64ep.infer import main

    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = True
    torch.npu.conv.allow_hf32 = True
    main(device="npu:0", draw_noise=initial_noise)
