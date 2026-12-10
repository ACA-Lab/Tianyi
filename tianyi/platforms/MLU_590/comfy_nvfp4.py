"""Decode ComfyUI NVFP4 weights on MLU."""

import torch


def dequantize_nvfp4(cls, packed, params):
    from comfy_kitchen.backends.eager.quantization import (
        E2M1_LUT,
        E2M1_LUT_CACHE,
        from_blocked,
    )

    dtype = params.orig_dtype
    cache_key = (packed.device, dtype)
    lut = E2M1_LUT_CACHE.get(cache_key)
    if lut is None:
        lut = E2M1_LUT.to(packed.device, dtype)
        E2M1_LUT_CACHE[cache_key] = lut

    low = packed & 0x0F
    high = packed >> 4
    values = torch.stack([high, low], dim=-1).view(*packed.shape[:-1], -1)
    values = torch.nn.functional.embedding(values.int(), lut).squeeze(-1)
    shape = values.shape
    values = values.reshape(shape[0], -1, 16)

    # MLU cannot cast E4M3 scales directly to BF16. Keep the scale arithmetic
    # on CPU and apply the resulting scales to the decoded weights on MLU.
    block_scales = from_blocked(
        params.block_scale.detach().to("cpu"),
        num_rows=shape[0],
        num_cols=shape[1] // 16,
    )
    scales = params.scale.detach().to("cpu").to(dtype) * block_scales.to(dtype)
    return (values * scales.to(packed.device).unsqueeze(-1)).view(shape).to(dtype)
