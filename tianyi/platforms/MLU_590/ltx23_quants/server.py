"""Round the merged FP8 weights on MLU using ComfyUI's per-layer seed."""

import ctypes

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def ancestral_noise(seed, count, offset):
    noise, offset = normal_noise(seed, count, offset)
    # Preserve the sign of zero in the archived noise stream.
    noise[noise == 0] = 0
    return noise, offset


def prepare():
    from comfy import float as casting
    from comfy import model_management

    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    philox = ctypes.CDLL("/opt/tianyi/fluffy-kontext/philox.so").philox_bytes
    philox.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    philox.restype = None
    original_round = casting.stochastic_rounding
    manual_cast = model_management.unet_manual_cast

    should_use_bf16 = model_management.should_use_bf16

    def prefer_bf16(device=None, *args, **kwargs):
        if device is None or torch.device(device).type == "mlu":
            return True
        return should_use_bf16(device, *args, **kwargs)

    def round_weight(value, dtype, seed=0):
        if value.device.type != "mlu" or dtype != torch.float8_e4m3fn:
            return original_round(value, dtype, seed=seed)
        rng = torch.empty(value.shape, dtype=torch.uint8, device="cpu")
        philox(rng.data_ptr(), rng.numel(), seed)
        return casting._ck_stochastic_rounding_fp8(value, rng.to(value.device), dtype)

    def unet_cast(
        weight_dtype,
        inference_device,
        supported_dtypes=(torch.float16, torch.bfloat16, torch.float32),
    ):
        if (
            weight_dtype is None
            and getattr(inference_device, "type", None) == "mlu"
            and torch.bfloat16 in supported_dtypes
        ):
            return torch.bfloat16
        return manual_cast(weight_dtype, inference_device, supported_dtypes)

    model_management.should_use_bf16 = prefer_bf16
    model_management.unet_manual_cast = unet_cast
    casting.stochastic_rounding = round_weight
    install_er_sde_cpu_schedule()
    install_sampler(ancestral_noise)


if __name__ == "__main__":
    run(prepare)
