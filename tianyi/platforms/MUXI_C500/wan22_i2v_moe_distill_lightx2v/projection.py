"""Apply the Wan2.2 time embeddings with the A100 BF16 reduction order."""

from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch

from tianyi.platforms.MUXI_C500._matmul import library, matmul

library.projection_mm.argtypes = library.batched_mm.argtypes
library.projection_mm.restype = None


def time_projection(layer, x):
    weight = layer._get_actual_weight()
    bias = layer._get_actual_bias()
    width, channels = weight.shape
    # The two wide matrices reduce alternating 32-channel tiles independently.
    groups = 1 if width == 256 else 2

    def split(t):
        return (
            t.reshape(-1, width // (groups * 32), groups, 32)
            .permute(2, 0, 1, 3)
            .flatten(2)
        )

    kernel = library.batched_mm if width == channels else library.projection_mm
    inputs = split(x.cpu())
    parts = []
    for rows in weight.T.split(1024):
        product = matmul(inputs, split(rows.cpu()).transpose(1, 2), kernel=kernel)
        parts.append(product.sum(0))
    return (torch.cat(parts, dim=1) + bias.cpu().float()).to(x)


def project_time(infer, module, weights, *args, **kwargs):
    with ExitStack() as stack:
        for name in ("time_embedding_0", "time_embedding_2", "time_projection_1"):
            layer = getattr(weights, name)
            stack.enter_context(
                patch.object(layer, "apply", partial(time_projection, layer))
            )
        return infer(module, weights, *args, **kwargs)
