"""Adapt FP8 weight casting for ComfyUI on MLU590."""

from contextlib import nullcontext
from functools import wraps

import torch


def enable_fp8_casts(management, rounding):
    unet_dtype = management.unet_dtype
    cast_to = management.cast_to
    tensor_to = torch.Tensor.to
    stochastic_rounding = rounding.stochastic_rounding
    half_dtypes = (torch.float16, torch.bfloat16)

    @wraps(unet_dtype)
    def weight_dtype(
        device=None, model_params=0, supported_dtypes=None, weight_dtype=None
    ):
        args = management.args
        explicit = (
            args.fp32_unet,
            args.fp64_unet,
            args.bf16_unet,
            args.fp16_unet,
            args.fp8_e4m3fn_unet,
            args.fp8_e5m2_unet,
            args.fp8_e8m0fnu_unet,
        )
        if (
            management.is_mlu()
            and weight_dtype in management.FLOAT8_TYPES
            and not any(explicit)
        ):
            return weight_dtype
        options = (
            {} if supported_dtypes is None else {"supported_dtypes": supported_dtypes}
        )
        return unet_dtype(device, model_params, weight_dtype=weight_dtype, **options)

    @wraps(tensor_to)
    def to(tensor, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None and args and isinstance(args[0], torch.dtype):
            dtype = args[0]
        if tensor.dtype == torch.float8_e4m3fn and dtype in half_dtypes:
            tensor = tensor_to(tensor, torch.float32)
        return tensor_to(tensor, *args, **kwargs)

    @wraps(cast_to)
    def cast(
        weight,
        dtype=None,
        device=None,
        non_blocking=False,
        copy=False,
        stream=None,
        r=None,
    ):
        target = weight.device if device is None else device
        if (
            weight.dtype != torch.float8_e4m3fn
            or dtype not in half_dtypes
            or target.type != "mlu"
        ):
            return cast_to(weight, dtype, device, non_blocking, copy, stream, r)
        context = nullcontext() if stream is None else stream
        if stream is not None and hasattr(stream, "as_context"):
            context = stream.as_context(stream)
        with context:
            converted = tensor_to(weight, torch.float32, copy=copy).to(dtype)
            if converted.device != target:
                converted = converted.to(target, non_blocking=non_blocking)
            if r is not None:
                r.copy_(converted)
                return r
            return converted

    @wraps(stochastic_rounding)
    def round_weight(value, dtype, seed=0):
        if dtype != torch.float8_e4m3fn or not value.is_mlu:
            return stochastic_rounding(value, dtype, seed)
        rng = torch.Generator(device=value.device).manual_seed(seed)
        output = torch.empty_like(value, dtype=dtype)
        slices = max(1, value.numel() / (4096 * 4096))
        size = max(1, round(value.shape[0] / slices))
        for start in range(0, value.shape[0], size):
            section = slice(start, start + size)
            rounded = rounding.manual_stochastic_round_to_float8(
                value[section], dtype, generator=rng
            )
            if rounded.dtype != torch.float16:
                return stochastic_rounding(value, dtype, seed)
            output[section].copy_(rounded.to(torch.float32).to(dtype))
        return output

    management.unet_dtype = weight_dtype
    management.cast_to = cast
    torch.Tensor.to = to
    rounding.stochastic_rounding = round_weight
