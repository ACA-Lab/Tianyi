"""Keep Yume's time embeddings in FP32 inside the BF16 sampling loop."""

from contextlib import contextmanager

import torch
from torch.nn import functional

_linear = functional.linear


def _fp32_linear(input, weight, bias=None):
    return _linear(
        input.float(), weight.float(), None if bias is None else bias.float()
    )


@contextmanager
def _fp32_scope():
    # Disabling autocast alone leaves BF16 projection weights on FP32 inputs.
    with torch.autocast("mlu", enabled=False):
        previous = functional.linear
        functional.linear = _fp32_linear
        try:
            yield
        finally:
            functional.linear = previous


def autocast(enabled=True, dtype=None):
    if enabled and dtype is torch.float32:
        return _fp32_scope()
    return torch.autocast("mlu", enabled=enabled and dtype is not None, dtype=dtype)
