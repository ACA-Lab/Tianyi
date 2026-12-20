"""Export the A100 rounding tables for the SpatialGen text encoder."""

import numpy as np
import torch
from torch.nn.functional import gelu

from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.capture import (
    attention,
    delta,
    interval,
)

if __name__ == "__main__":
    inputs = interval(0, 2)
    rsqrt = delta(torch.rsqrt(inputs), inputs.double().rsqrt())
    half = torch.arange(65536, device="cuda").short().view(torch.float16)
    np.savez_compressed(
        "/outputs/spatialgen.npz",
        gelu=gelu(half).cpu().numpy(),
        rsqrt=rsqrt.char().cpu().numpy(),
        exp2=np.concatenate(
            [
                attention(interval(e), "ex2", e).char().cpu().numpy()
                for e in range(-26, 7)
            ]
        ),
    )
