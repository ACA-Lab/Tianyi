"""Keep the FP16 sampler and BF16 VAE types in ComfyUI on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy import model_management

    torch.set_num_threads(8)
    original_bf16 = model_management.should_use_bf16
    original_fp64 = model_management.supports_fp64

    def should_use_bf16(device=None, *args, **kwargs):
        if device is not None and device.type == "mlu":
            return not model_management.FORCE_FP32
        return original_bf16(device, *args, **kwargs)

    def supports_fp64(device=None, *args, **kwargs):
        if device is not None and device.type == "mlu":
            return False
        return original_fp64(device, *args, **kwargs)

    model_management.should_use_bf16 = should_use_bf16
    model_management.supports_fp64 = supports_fp64


if __name__ == "__main__":
    run(prepare)
