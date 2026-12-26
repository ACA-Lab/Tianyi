"""Decode Gemma FP4 and cache the LTX-2 denoiser's static FP8 weights."""

from functools import wraps
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.ltx_audio_reactive.server import (
    install_rope,
    install_weight_decode,
)

CACHE_BYTES = 30 << 30
RESERVE_BYTES = 12 << 30


def prepare():
    import comfy.model_management as memory
    import comfy.text_encoders.llama as llama
    import comfy_kitchen
    from comfy.samplers import CFGGuider

    install_rope(llama)
    install_weight_decode(comfy_kitchen)
    use_bf16 = memory.should_use_bf16
    decode = comfy_kitchen.dequantize_per_tensor_fp8
    sample = CFGGuider.inner_sample

    @wraps(use_bf16)
    def native_bf16(device=None, *args, **kwargs):
        target = memory.get_torch_device() if device is None else device
        return target.type == "mlu" or use_bf16(device, *args, **kwargs)

    @wraps(sample)
    def inner_sample(guider, *args, **kwargs):
        # Only diffusion weights stay fixed across all 40 steps.
        weights = {
            id(w._qdata): w
            for w in guider.inner_model.diffusion_model.parameters()
            if hasattr(w, "_qdata") and w._qdata.ndim == 2
        }
        cache = {}
        remaining = CACHE_BYTES

        def cached(x, scale, output_type=None):
            nonlocal remaining
            weight = weights.get(id(x))
            if (
                weight is None
                or weight._params.scale is not scale
                or x.device.type != "mlu"
                or output_type not in (None, torch.bfloat16)
                or torch.is_grad_enabled()
            ):
                return decode(x, scale, output_type)
            if id(x) in cache:
                return cache[id(x)]
            value = decode(x, scale, output_type)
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

    memory.should_use_bf16 = native_bf16
    CFGGuider.inner_sample = inner_sample


if __name__ == "__main__":
    run(prepare)
