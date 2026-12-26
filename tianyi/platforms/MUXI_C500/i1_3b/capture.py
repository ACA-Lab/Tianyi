"""Capture the A100 rounding used for BF16 sampling and attention."""

import numpy as np

from tianyi.platforms.MUXI_C500.animegamer.capture import phase_table
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.capture import (
    attention,
    delta,
    interval,
)


def capture():
    x = interval(0, 2)
    rsqrt = delta(x.rsqrt(), x.double().rsqrt()).char().cpu().numpy()
    powers = [
        attention(interval(i), "ex2", i).char().cpu().numpy() for i in range(-26, 8)
    ]
    np.savez_compressed(
        "/outputs/i1.npz", phase=phase_table(), rsqrt=rsqrt, ex2=np.concatenate(powers)
    )


if __name__ == "__main__":
    capture()
