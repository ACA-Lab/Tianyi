"""Decode FP8 weights once per sampling stage, before the active LoRA changes."""

from functools import wraps
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run

CACHE_BYTES = 24 << 30
RESERVE_BYTES = 12 << 30


def prepare():
    import comfy.float
    import comfy_kitchen
    from comfy.samplers import CFGGuider

    decode = comfy_kitchen.dequantize_per_tensor_fp8
    rounding = comfy.float._ck_stochastic_rounding_fp8
    sample = CFGGuider.inner_sample

    def dequantize(x, scale, output_type=torch.bfloat16):
        if x.device.type != "mlu":
            return decode(x, scale, output_type)
        values = x.cpu().to(output_type)
        return (values * scale.to(device="cpu", dtype=output_type)).to(x.device)

    def round_fp8(value, rng, dtype):
        if value.device.type != "mlu":
            return rounding(value, rng, dtype)
        return rounding(value.cpu(), rng.cpu(), dtype).to(value.device)

    @wraps(sample)
    def inner_sample(guider, *args, **kwargs):
        model = guider.inner_model.diffusion_model
        weights = {
            id(w._qdata): w
            for w in model.parameters()
            if hasattr(w, "_qdata") and w._qdata.ndim == 2
        }
        remaining = CACHE_BYTES
        cache = {}

        def cached(x, scale, output_type=torch.bfloat16):
            nonlocal remaining
            weight = weights.get(id(x))
            if (
                weight is None
                or weight._params.scale is not scale
                or x.device.type != "mlu"
                or output_type != torch.bfloat16
                or torch.is_grad_enabled()
            ):
                return dequantize(x, scale, output_type)
            if id(x) in cache:
                return cache[id(x)]
            value = dequantize(x, scale, output_type)
            size = value.nbytes
            if (
                size <= remaining
                and torch.mlu.mem_get_info()[0] >= RESERVE_BYTES + size
            ):
                remaining -= size
                cache[id(x)] = value
            return value

        with patch.object(comfy_kitchen, "dequantize_per_tensor_fp8", cached):
            return sample(guider, *args, **kwargs)

    comfy_kitchen.dequantize_per_tensor_fp8 = dequantize
    comfy.float._ck_stochastic_rounding_fp8 = round_fp8
    CFGGuider.inner_sample = inner_sample


if __name__ == "__main__":
    run(prepare)
