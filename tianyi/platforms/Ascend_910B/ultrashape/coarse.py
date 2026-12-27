"""Build the coarse mesh for UltraShape with the 2,048-token HY3D-Bench model."""

from functools import partial

import torch

from tianyi.models.hy3d_bench_2048.infer import main, reconstruct
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(partial(reconstruct, seed_device=torch.npu))
