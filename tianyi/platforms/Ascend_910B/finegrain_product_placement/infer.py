"""Place a product cutout in a scene with Finegrain on Ascend 910B."""

import torch
import torch_npu  # noqa: F401

from tianyi.models.finegrain_product_placement.infer import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator

if __name__ == "__main__":
    torch.npu.set_device(0)
    with cpu_generator():
        main(device="npu:0")
