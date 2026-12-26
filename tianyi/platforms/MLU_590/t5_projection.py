"""Accumulate T5 projections in blocks at the model precision."""

import torch


def project(layer, width, hidden):
    # Match the rounding between partial products in the A100 T5 projections.
    rows = hidden.reshape(-1, hidden.shape[-1])
    total = None
    for x, weight in zip(rows.split(width, 1), layer.weight.split(width, 1)):
        a, b = x.contiguous(), weight.contiguous().t()
        total = torch.mm(a, b) if total is None else torch.addmm(total, a, b)
    return total.reshape(*hidden.shape[:-1], -1)
