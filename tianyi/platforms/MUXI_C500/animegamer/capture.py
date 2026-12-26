"""Record the A100 rounding used by the AnimeGamer video decoder."""

import math

import numpy as np
import torch
from torch.cuda.jiterator import _create_jit_fn

from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.capture import flash_math, interval


def time_embeddings():
    frequencies = torch.exp(-math.log(10000) * torch.arange(960).float() / 960)
    angles = torch.arange(1000, device="cuda")[:, None] * frequencies.cuda()
    return torch.cat((angles.cos(), angles.sin()), dim=1).half().cpu().numpy()


def phase_table():
    # One quadrant covers the 23-bit phase index of the CUDA sine instruction.
    phase = _create_jit_fn("""
    template <typename T> T phase(T index) {
        double cycles = (double(index) + 0.125) / 33554432.0;
        return __sinf(__double2float_ru(cycles / 0.15915493667125701904));
    }
    """)
    return (
        phase(torch.arange(1 << 23, device="cuda", dtype=torch.float32)).cpu().numpy()
    )


def rounding(exponents, operation):
    offsets = []
    for exponent in exponents:
        x = interval(exponent)
        if operation == "sqrt":
            x = x.cpu()
            values = x.sqrt()
            reference = x.double().sqrt()
        else:
            values = torch.empty_like(x)
            flash_math[(x.numel() // 256,)](x, values, False)
            reference = x.double().exp2()
        offsets.append(
            (values.view(torch.int32) - reference.float().view(torch.int32))
            .char()
            .cpu()
            .numpy()
        )
    return np.concatenate(offsets)


if __name__ == "__main__":
    np.savez_compressed(
        "/outputs/animegamer.npz",
        time=time_embeddings(),
        phase=phase_table(),
        sqrt=rounding((-1, 0), "sqrt"),
        exp2=rounding(range(-5, 0), "exp2"),
    )
