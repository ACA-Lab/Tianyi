"""Record device rounding for SANA's BF16 Gemma and timestep embeddings."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.capture import (
    attention,
    delta,
    interval,
)


def capture():
    x = interval(0, 2)
    rsqrt = delta(x.rsqrt(), x.double().rsqrt()).char()
    ex2 = [attention(interval(i), "ex2", i).char().cpu().numpy() for i in range(-26, 8)]
    values = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    gelu = F.gelu(values, approximate="tanh")
    freq = torch.arange(128, dtype=torch.float32, device="cuda") * (
        -math.log(10000) / 128
    )
    np.savez_compressed(
        "/outputs/sana.npz",
        rsqrt=rsqrt.cpu().numpy(),
        ex2=np.concatenate(ex2),
        gelu=gelu.view(torch.int16).cpu().numpy(),
        frequencies=freq.exp().cpu().numpy(),
    )


if __name__ == "__main__":
    capture()
