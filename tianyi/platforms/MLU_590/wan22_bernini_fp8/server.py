"""Select the archived Bernini FP8 and RoPE paths in ComfyUI."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    import comfy_kitchen
    from comfy import model_management

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    native_dequantize = comfy_kitchen.dequantize_per_tensor_fp8
    native_bf16 = model_management.should_use_bf16
    native_fp64 = model_management.supports_fp64

    def dequantize(weight, scale, output_type=torch.bfloat16):
        if weight.device.type == "mlu" and output_type in (
            torch.float16,
            torch.bfloat16,
        ):
            # MLU casts FP8 to FP32 first and multiplies in the original output dtype.
            return weight.float().to(output_type) * scale.to(output_type)
        return native_dequantize(weight, scale, output_type)

    def should_use_bf16(device=None, *args, **kwargs):
        if device is not None and device.type == "mlu":
            return True
        return native_bf16(device, *args, **kwargs)

    def supports_fp64(device=None):
        if device is not None and device.type == "mlu":
            return False
        return native_fp64(device)

    comfy_kitchen.dequantize_per_tensor_fp8 = dequantize
    model_management.should_use_bf16 = should_use_bf16
    model_management.supports_fp64 = supports_fp64


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
