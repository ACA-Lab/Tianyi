"""Expand packed Wan token indices without the Triton kernel."""

import torch


def pnp_repeat(x, repeats, output_size=None, triton_pnp_repeat=True):
    if x.size(0) == 0:
        return x
    return torch.repeat_interleave(x, repeats, dim=0, output_size=output_size)
