"""Export A100 exponential and reciprocal square root rounding for Wan-Alpha."""

import numpy as np
import torch
from torch.cuda.jiterator import _create_jit_fn

from tianyi.platforms.MUXI_C500.aim_base.capture import offsets

if __name__ == "__main__":
    exp2 = _create_jit_fn(
        "template <typename T> T exp2_approx(T x) { float y; "
        'asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }'
    )
    fraction = torch.arange(1 << 23, dtype=torch.float32, device="cuda") / (1 << 23)
    rsqrt = offsets(127 << 23, 1 << 24, torch.rsqrt, lambda x: 1 / np.sqrt(x))
    np.savez_compressed(
        "/outputs/wan-alpha.npz", rsqrt=rsqrt, exp2=exp2(fraction).cpu().numpy()
    )
