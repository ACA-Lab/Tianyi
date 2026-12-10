"""Run ComfyUI with the MLU port of the NVFP4 dequantization path."""

import runpy
import sys

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.comfy_nvfp4 import dequantize_nvfp4
from tianyi.platforms.MLU_590.precision import set_precision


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
