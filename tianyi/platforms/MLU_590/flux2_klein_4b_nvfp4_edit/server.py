"""Run ComfyUI with the MLU port of the NVFP4 dequantization path."""

import runpy
import sys

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision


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


def main():
    sys.argv[0] = str(COMFY / "main.py")
    sys.path.insert(0, str(COMFY))
    set_precision()

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management
    import comfy.quant_ops

    original = comfy.model_management.should_use_bf16

    def should_use_bf16(
        device=None, model_params=0, prioritize_performance=True, manual_cast=False
    ):
        if comfy.model_management.is_mlu():
            return (
                torch.mlu.get_device_properties(
                    device or torch.mlu.current_device()
                ).major
                > 3
            )
        return original(device, model_params, prioritize_performance, manual_cast)

    comfy.model_management.should_use_bf16 = should_use_bf16
    comfy.quant_ops.TensorCoreNVFP4Layout.dequantize = classmethod(dequantize_nvfp4)
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
