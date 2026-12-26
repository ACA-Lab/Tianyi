"""E4M3 conversion and stochastic rounding for LTX-2.3 on MLU590."""

from functools import lru_cache, wraps

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from tianyi.platforms.MLU_590.fp8 import widening_table

FP8 = torch.float8_e4m3fn


@lru_cache(maxsize=1)
def half_tables(device):
    # Signed int16 order lets both lookups index every FP16 bit pattern.
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cpu").short()
    values = bits.view(torch.float16)
    powers = torch.pow(2.0, values)
    codes = values.to(FP8).view(torch.uint8).half()
    return powers.to(device), codes.to(device)


def lookup(x, table):
    def select(block):
        if block.dtype == FP8:
            indices = block.view(torch.uint8).int()
        else:
            indices = block.view(torch.int16).int().add_(32768)
        return F.embedding(indices, table.view(-1, 1)).squeeze(-1)

    # Bound temporary index storage for large projections.
    limit = 4194304
    if x.numel() <= limit or not x.is_contiguous():
        return select(x)
    result = torch.empty_like(x, dtype=table.dtype)
    for src, dst in zip(x.view(-1).split(limit), result.view(-1).split(limit)):
        dst.copy_(select(src))
    return result


class RoundingOps(TorchDispatchMode):
    """Keep comfy-kitchen's random draw and two base-2 powers on MLU."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (
            func is torch.ops.aten.randint.low_generator
            and kw.get("dtype") == torch.uint8
        ):
            return func(*args, **dict(kw, dtype=torch.int32)).byte()
        if (
            func is torch.ops.aten.pow.Scalar
            and args[0] == 2.0
            and args[1].dtype == torch.float16
        ):
            powers, _ = half_tables(args[1].device)
            return lookup(args[1], powers)
        cast = (func is torch.ops.aten._to_copy.default and kw == {"dtype": FP8}) or (
            func is torch.ops.aten.to.dtype and args[1:] == (FP8,)
        )
        if cast and args[0].dtype == torch.float16:
            _, codes = half_tables(args[0].device)
            return lookup(args[0], codes).byte().view(FP8)
        return func(*args, **kw)


def install():
    import comfy.float as comfy_float
    from comfy_kitchen.backends import eager

    dequantize = eager.dequantize_per_tensor_fp8
    rounding = comfy_float.stochastic_rounding

    @wraps(dequantize)
    def decode(x, scale, output_type=torch.bfloat16):
        if (
            x.device.type == "mlu"
            and x.dtype == FP8
            and output_type in (torch.float16, torch.bfloat16)
        ):
            return lookup(x, widening_table(x.device, output_type)) * scale.to(
                output_type
            )
        return dequantize(x, scale, output_type)

    @wraps(rounding)
    def stochastic_rounding(value, dtype, seed=0):
        if value.device.type == "mlu" and dtype == FP8:
            with RoundingOps():
                return rounding(value, dtype, seed)
        return rounding(value, dtype, seed)

    eager.dequantize_per_tensor_fp8 = decode
    comfy_float.stochastic_rounding = stochastic_rounding
