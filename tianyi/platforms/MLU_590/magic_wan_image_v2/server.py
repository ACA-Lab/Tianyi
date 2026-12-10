"""Select native ComfyUI device capabilities for Magic Wan Image V2."""

import warnings

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy import model_management

    torch.set_num_threads(8)
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )
    original_bf16 = model_management.should_use_bf16
    original_fp64 = model_management.supports_fp64

    def uses_mlu(device):
        return (
            model_management.is_mlu()
            if device is None
            else torch.device(device).type == "mlu"
        )

    def should_use_bf16(device=None, *args, **kwargs):
        if uses_mlu(device):
            return (
                not model_management.FORCE_FP32
                and torch.mlu.get_device_properties(device).major > 3
            )
        return original_bf16(device, *args, **kwargs)

    def supports_fp64(device=None):
        if uses_mlu(device):
            return False
        return original_fp64(device)

    model_management.should_use_bf16 = should_use_bf16
    model_management.supports_fp64 = supports_fp64


if __name__ == "__main__":
    run(prepare)
