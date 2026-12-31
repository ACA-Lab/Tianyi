"""Expand FP8 values on Ascend without a direct FP8 to BF16 device cast."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import embedding

from tianyi.platforms.Ascend_910B.noise import philox_words


def rounding_bytes(seed, shape):
    # A100 writes the low byte of each Philox word in four thread-sized blocks.
    count = shape.numel()
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    columns = np.arange(threads, dtype=np.uint64)
    result = np.empty(count, dtype=np.uint8)
    for counter, start in enumerate(range(0, count, 4 * threads)):
        words = philox_words(seed, columns, counter)
        block = result[start : start + 4 * threads]
        block[:] = np.concatenate(words)[: block.size]
    return torch.from_numpy(result.reshape(shape))


@lru_cache(maxsize=8)
def fp8_table(dtype, output_type, device):
    bits = torch.arange(256, dtype=torch.uint8, device="cpu")
    return bits.view(dtype).to(output_type).to(device).view(-1, 1)


def install():
    import comfy_kitchen
    from comfy_kitchen.backends.eager.quantization import dequantize_nvfp4

    native_fp8 = comfy_kitchen.dequantize_per_tensor_fp8
    native_nvfp4 = comfy_kitchen.dequantize_nvfp4

    def fp8(x, scale, output_type=torch.bfloat16):
        if x.device.type != "npu":
            return native_fp8(x, scale, output_type)
        table = fp8_table(x.dtype, output_type, x.device)
        values = embedding(x.view(torch.uint8).int(), table).squeeze(-1)
        return values * scale.to(output_type)

    def nvfp4(
        qx, per_tensor_scale, block_scales, output_type=torch.bfloat16, hi_first=True
    ):
        if qx.device.type != "npu":
            return native_nvfp4(
                qx, per_tensor_scale, block_scales, output_type, hi_first
            )
        raw = block_scales.view(torch.uint8).cpu().view(block_scales.dtype)
        scales = raw.to(output_type).to(qx.device)
        return dequantize_nvfp4(qx, per_tensor_scale, scales, output_type, hi_first)

    comfy_kitchen.dequantize_per_tensor_fp8 = fp8
    comfy_kitchen.dequantize_nvfp4 = nvfp4


def install_writeback():
    import comfy.float as rounding
    from comfy_kitchen.backends.eager.quantization import stochastic_rounding_fp8

    def writeback(value, rng, dtype):
        if value.device.type != "npu":
            return stochastic_rounding_fp8(value, rng, dtype)
        # Keep ComfyUI's random bytes. NPU rounding changes some LoRA weights.
        rounded = stochastic_rounding_fp8(value.cpu(), rng.cpu(), dtype)
        return rounded.view(torch.uint8).to(value.device).view(dtype)

    rounding._ck_stochastic_rounding_fp8 = writeback
