"""Run Qwen-Image Rebalance V1 with native ComfyUI sampling on MLU590."""

import sys
from contextlib import contextmanager

import torch

from tianyi.models.comfy_video import image_requests
from tianyi.platforms.MLU_590.precision import set_precision


def fp8_cast_needed(source_dtype, target_dtype):
    half = (torch.float16, torch.bfloat16)
    fp8 = torch.float8_e4m3fn
    return (source_dtype == fp8 and target_dtype in half) or (
        target_dtype == fp8 and source_dtype in half
    )


@contextmanager
def allow_fp8_casts():
    # Native ComfyUI casts and copies FP8 parameters directly in several paths.
    original_to = torch.Tensor.to
    original_copy = torch.Tensor.copy_

    def to(tensor, *args, **kwargs):
        if tensor.device.type == "mlu":
            options = {key: val for key, val in kwargs.items() if key != "copy"}
            device, dtype, *_ = torch._C._nn._parse_to(*args, **options)
            if (device is None or device.type == "mlu") and fp8_cast_needed(
                tensor.dtype, dtype
            ):
                tensor = original_to(tensor, dtype=torch.float32)
        return original_to(tensor, *args, **kwargs)

    def copy(destination, source, non_blocking=False):
        if destination.device.type == "mlu" and fp8_cast_needed(
            source.dtype, destination.dtype
        ):
            source = original_to(source, device=destination.device)
            source = original_to(source, dtype=torch.float32)
            source = original_to(source, dtype=destination.dtype)
        return original_copy(destination, source, non_blocking=non_blocking)

    torch.Tensor.to = to
    torch.Tensor.copy_ = copy
    try:
        yield
    finally:
        torch.Tensor.to = original_to
        torch.Tensor.copy_ = original_copy


def round_fp8(value, rng, dtype):
    if value.device.type != "mlu" or dtype != torch.float8_e4m3fn:
        from comfy_kitchen.backends.eager.quantization import stochastic_rounding_fp8

        return stochastic_rounding_fp8(value, rng, dtype)

    value = value.half()
    absolute = value.abs()
    sign = torch.where(absolute == 0, 0, torch.sign(value))
    exponent = (torch.floor(torch.log2(absolute)) + 7).clamp(0, 15)
    power = torch.full_like(exponent, 2.0) ** (exponent - 7)
    normal = exponent != 0
    mantissa = torch.where(normal, (absolute / power - 1.0) * 8, absolute / 2.0**-9)
    mantissa += rng.to(mantissa.dtype) * (1.0 / 256.0)
    rounded = mantissa.floor() / 8
    sign *= torch.where(normal, power * (1.0 + rounded), 2.0**-6 * rounded)
    return sign.clamp_(-448.0, 448.0).to(dtype)


def main():
    requests = image_requests(__doc__)

    sys.modules["triton"] = None
    sys.argv[1:] = ["--disable-api-nodes", "--disable-dynamic-vram"]
    import comfy.options

    comfy.options.enable_args_parsing()
    set_precision()
    import comfy.float

    from tianyi.models.qwen_image_rebalance_v1.infer import main as run_rebalance

    original_round = comfy.float._ck_stochastic_rounding_fp8
    comfy.float._ck_stochastic_rounding_fp8 = round_fp8
    try:
        with allow_fp8_casts():
            run_rebalance(requests)
    finally:
        comfy.float._ck_stochastic_rounding_fp8 = original_round


if __name__ == "__main__":
    main()
