"""Round HunyuanVideo activations once, after evaluating them in FP32."""

from functools import wraps

import torch
import torch.nn.functional as F


def activation_table(fn, dtype):
    # Every FP16 or BF16 bit pattern fits in a signed 16-bit index.
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cpu")
    values = bits.short().view(dtype).float()
    return fn(values).to(dtype)


def lookup(table, x):
    indices = x.contiguous().view(torch.int16).reshape(-1).int() + 32768
    return torch.index_select(table, 0, indices).reshape_as(x)


def install():
    from hyvideo.modules import embed_layers

    silu, gelu = F.silu, F.gelu
    embedding = embed_layers.timestep_embedding
    silu_tables = {
        dtype: activation_table(silu, dtype).to("mlu:0")
        for dtype in (torch.float16, torch.bfloat16)
    }
    gelu_table = activation_table(
        lambda x: gelu(x, approximate="tanh"), torch.bfloat16
    ).to("mlu:0")

    @wraps(silu)
    def rounded_silu(input, inplace=False):
        if not inplace and input.device.type == "mlu" and input.dtype in silu_tables:
            return lookup(silu_tables[input.dtype], input)
        return silu(input, inplace=inplace)

    @wraps(gelu)
    def rounded_gelu(input, approximate="none"):
        if (
            approximate == "tanh"
            and input.device.type == "mlu"
            and input.dtype == torch.bfloat16
        ):
            return lookup(gelu_table, input)
        return gelu(input, approximate=approximate)

    cache = {}

    @wraps(embedding)
    def timestep_embedding(t, dim, max_period=10000):
        if t.device.type != "mlu" or t.numel() != 1:
            return embedding(t, dim, max_period)
        key = (t.item(), t.dtype, dim, max_period)
        if key not in cache:
            native = embedding(t, dim, max_period)
            reference = embedding(t.cpu(), dim, max_period)
            # Preserve the native FP32 result when BF16 rounding agrees.
            if not torch.equal(native.bfloat16().cpu(), reference.bfloat16()):
                native = reference.to(t.device)
            cache[key] = native
        return cache[key]

    F.silu = rounded_silu
    F.gelu = rounded_gelu
    embed_layers.timestep_embedding = timestep_embedding
