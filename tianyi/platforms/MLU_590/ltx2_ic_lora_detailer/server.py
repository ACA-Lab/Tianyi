"""Reuse decoded FP8 diffusion weights during a single Detailer sampling pass."""

from functools import wraps

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run

CACHE_BYTES = 30 << 30
RESERVE_BYTES = 12 << 30


def prepare():
    from comfy.quant_ops import TensorCoreFP8E4M3Layout
    from comfy.samplers import CFGGuider

    sample = CFGGuider.inner_sample
    decode = TensorCoreFP8E4M3Layout.dequantize

    @wraps(sample)
    def inner_sample(guider, *args, **kwargs):
        # Limit reuse to this prompt's fixed LoRA weights, never activations.
        model = guider.inner_model.diffusion_model
        weights = {
            id(w._qdata): w
            for w in model.parameters()
            if hasattr(w, "_qdata") and w._qdata.dtype == torch.float8_e4m3fn
        }
        cache = {}
        remaining = CACHE_BYTES

        def dequantize(cls, data, params):
            nonlocal remaining
            weight = weights.get(id(data))
            if (
                weight is None
                or weight._params.scale is not params.scale
                or params.orig_dtype != torch.bfloat16
                or data.device.type != "mlu"
                or torch.is_grad_enabled()
            ):
                return decode(data, params)
            key = id(data)
            if key in cache:
                return cache[key]
            value = decode(data, params)
            size = value.nbytes
            if (
                size <= remaining
                and torch.mlu.mem_get_info()[0] >= RESERVE_BYTES + size
            ):
                cache[key] = value
                remaining -= size
            return value

        TensorCoreFP8E4M3Layout.dequantize = classmethod(dequantize)
        try:
            return sample(guider, *args, **kwargs)
        finally:
            del TensorCoreFP8E4M3Layout.dequantize

    CFGGuider.inner_sample = inner_sample


if __name__ == "__main__":
    run(prepare)
