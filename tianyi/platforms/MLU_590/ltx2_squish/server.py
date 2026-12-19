"""Use the original FP8 casts and Euler CFG++ schedule on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    import comfy.float as casting
    import comfy_kitchen

    install_er_sde_cpu_schedule()
    decode = comfy_kitchen.dequantize_per_tensor_fp8
    rounding = casting.stochastic_rounding
    fp8_types = (torch.float8_e4m3fn, torch.float8_e5m2)

    def dequantize(x, scale, output_type=torch.bfloat16):
        if x.device.type != "mlu" or x.dtype not in fp8_types:
            return decode(x, scale, output_type)
        values = x.cpu().to(output_type) * scale.to(device="cpu", dtype=output_type)
        return values.to(x.device)

    def round_fp8(value, dtype, seed=0):
        if (
            value.device.type != "mlu"
            or dtype not in fp8_types
            or not casting._CK_STOCHASTIC_ROUNDING_AVAILABLE
        ):
            return rounding(value, dtype, seed)
        # MLU randint needs an integer buffer wider than the kernel's byte input.
        generator = torch.Generator(device=value.device).manual_seed(seed)
        rng = torch.randint(
            0,
            256,
            value.size(),
            dtype=torch.int32,
            device=value.device,
            generator=generator,
        )
        result = casting._ck_stochastic_rounding_fp8(
            value.cpu(), rng.to(torch.uint8).cpu(), dtype
        )
        return result.to(value.device)

    comfy_kitchen.dequantize_per_tensor_fp8 = dequantize
    casting.stochastic_rounding = round_fp8


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
