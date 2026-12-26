"""Run Wan-Alpha's two VAE decodes and UniPC sampler on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.server import enable_mlu_streams


def prepare():
    from comfy import model_management

    native_fp64 = model_management.supports_fp64
    native_bf16 = model_management.should_use_bf16

    def supports_fp64(device=None):
        # Comfy computes RoPE phases on CPU when the device lacks FP64.
        if device is not None and device.type == "mlu":
            return False
        return native_fp64(device)

    def should_use_bf16(device=None, *args, **kwargs):
        if device is not None and device.type != "mlu":
            return native_bf16(device, *args, **kwargs)
        with torch.mlu.device(device):
            return torch.mlu.is_bf16_supported(including_emulation=False)

    enable_mlu_streams(model_management)
    model_management.synchronize = torch.mlu.synchronize
    model_management.supports_fp64 = supports_fp64
    model_management.should_use_bf16 = should_use_bf16
    install(solve_on_cpu)


if __name__ == "__main__":
    run(prepare)
