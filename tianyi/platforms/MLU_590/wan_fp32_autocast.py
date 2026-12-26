"""Preserve Wan's FP32 linear and layer-normalization scopes on MLU590."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional

_fp32 = ContextVar("wan_fp32_autocast", default=False)
_linear = functional.linear
_layer_norm = functional.layer_norm


def _float(tensor):
    return tensor.float() if tensor is not None else None


def linear(input, weight, bias=None):
    if _fp32.get():
        return _linear(input.float(), weight.float(), _float(bias))
    return _linear(input, weight, bias)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    if _fp32.get():
        return _layer_norm(
            input.float(), normalized_shape, _float(weight), _float(bias), eps
        )
    return _layer_norm(input, normalized_shape, weight, bias, eps)


@contextmanager
def autocast(enabled=True, dtype=None):
    if dtype != torch.float32:
        with torch.autocast("mlu", enabled=enabled, dtype=dtype):
            yield
        return
    token = _fp32.set(enabled)
    try:
        with torch.autocast("mlu", enabled=False):
            yield
    finally:
        _fp32.reset(token)


def install():
    functional.linear = linear
    functional.layer_norm = layer_norm
