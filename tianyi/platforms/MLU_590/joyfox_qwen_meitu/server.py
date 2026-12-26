"""Start ComfyUI with the MeiTu BF16 and FP8 capability checks."""

import os
import runpy
import sys
from functools import wraps
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.comfy_fp8 import enable_fp8_casts


def enable_bf16(management):
    original = management.should_use_bf16

    @wraps(original)
    def should_use_bf16(
        device=None, model_params=0, prioritize_performance=True, manual_cast=False
    ):
        if management.is_mlu() and not management.FORCE_FP32:
            if device is None:
                device = management.get_torch_device()
            if torch.device(device).type == "mlu":
                props = torch.mlu.get_device_properties(device)
                return props.major > 3 or torch.mlu.is_bf16_supported()
        return original(device, model_params, prioritize_performance, manual_cast)

    management.should_use_bf16 = should_use_bf16


def main():
    root = Path(os.environ["TIANYI_COMFY_ROOT"])
    sys.path.insert(0, str(root))

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.float
    import comfy.model_management

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    enable_bf16(comfy.model_management)
    enable_fp8_casts(comfy.model_management, comfy.float)
    runpy.run_path(str(root / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
