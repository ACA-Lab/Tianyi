"""Reuse dequantized Wan weights across the 30 steps of one sample."""

import os
from contextvars import ContextVar
from functools import wraps

import torch
from comfy import sample
from comfy.ldm.wan.model import WanModel
from comfy.quant_ops import TensorCoreFP8E4M3Layout

CACHE_LIMIT = int(os.environ["TIANYI_MLU_WAN_CACHE_GIB"]) << 30
sample_cache = ContextVar("sample_cache", default=None)
in_wan = ContextVar("in_wan", default=False)
sample_video = sample.sample
forward = WanModel.forward
dequantize = TensorCoreFP8E4M3Layout.dequantize


class WeightCache:
    def __init__(self):
        self.weights = {}
        self.size = 0

    def get(self, data, scale):
        key = (data.device, data.data_ptr(), data.shape, scale.device, scale.data_ptr())
        if key in self.weights:
            return self.weights[key][2]

        value = unpack(data, scale)
        size = value.numel() * value.element_size()
        if self.size + size <= CACHE_LIMIT:
            # Keep both sources alive so their addresses cannot be reused.
            self.weights[key] = (data, scale, value)
            self.size += size
        return value


def unpack(data, scale):
    codes = data.detach().contiguous().view(torch.uint8).cpu()
    weight = codes.view(torch.float8_e4m3fn).half()
    return (weight * scale.detach().cpu().half()).to(data.device)


def dequantize_weight(cls, qdata, params):
    if not (
        qdata.device.type == "mlu"
        and qdata.dtype == torch.float8_e4m3fn
        and params.orig_dtype == torch.float16
        and params.scale.dtype == torch.float32
        and params.scale.numel() == 1
    ):
        return dequantize(qdata, params)

    cache = sample_cache.get()
    if cache is not None and in_wan.get() and qdata.ndim == 2 and qdata.is_contiguous():
        return cache.get(qdata, params.scale)
    return unpack(qdata, params.scale)


@wraps(sample_video)
def sample_with_cache(*args, **kwargs):
    token = sample_cache.set(WeightCache())
    try:
        return sample_video(*args, **kwargs)
    finally:
        sample_cache.reset(token)


@wraps(forward)
def wan_forward(self, *args, **kwargs):
    token = in_wan.set(True)
    try:
        return forward(self, *args, **kwargs)
    finally:
        in_wan.reset(token)


TensorCoreFP8E4M3Layout.dequantize = classmethod(dequantize_weight)
sample.sample = sample_with_cache
WanModel.forward = wan_forward

NODE_CLASS_MAPPINGS = {}
