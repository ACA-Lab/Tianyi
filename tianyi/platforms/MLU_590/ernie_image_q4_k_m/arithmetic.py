"""FP32 reductions and elementary functions for the Ministral attention kernels."""

import math
from functools import lru_cache

import torch

from .tables import load


def rsqrt(x):
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) - 127) // 2
    index = bits - ((127 + 2 * exponent) << 23)
    return torch.ldexp(load("rsqrt")[index.long()], -exponent)


def reciprocal(x):
    bits = x.contiguous().view(torch.int32)
    return torch.ldexp(load("rcp")[(bits & 0x7FFFFF).long()], 127 - (bits >> 23))


def exp2(x):
    index = (-x.clamp(min=-126.0) * (2**24)).floor().long()
    y = torch.ldexp(load("exp2")[index & 0xFFFFFF], -(index >> 24).int())
    return torch.where(x < -126.0, 0.0, y)


def exp(x):
    # Reduce x to an integer exponent and a fraction using the two FP32 parts of log2(e).
    x = x.clamp(min=-104)

    def constant(bits):
        return torch.tensor(bits, dtype=torch.int32).view(torch.float32)

    exponent = (
        torch.addcmul(torch.tensor(0.5), x, constant(0x3BBB989D)).clamp(0, 1).double()
        * 252
    ).floor().int() - 126
    fraction = torch.addcmul(-exponent.float(), x, constant(0x3FB8AA3B))
    fraction = torch.addcmul(fraction, x, constant(0x32A57060))
    index = (fraction * 16777216).trunc().long()
    mantissa = load("positive")[index & 0xFFFFFF]
    negative = index < 0
    if negative.any():
        mantissa[negative] = exp2(fraction[negative])
    return torch.ldexp(mantissa, exponent + (index.clamp(min=0) >> 24).int())


@lru_cache(maxsize=2)
def log_table(fast):
    if fast:
        return torch.cat([load(f"lg{i}") for i in range(8)]) * math.log(2)
    return torch.cat([load(f"ln{i}") for i in range(8)])


def log(x, *, fast=False):
    index = x.contiguous().view(torch.int32) - (127 << 23)
    values = log_table(fast)[index.clamp_min(0).long()]
    if index.min() < 0:
        return torch.where(x < 1, x.double().log().float(), values)
    return values
