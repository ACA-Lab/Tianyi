"""Cast BF16 weights through the E4M3FN bit patterns used by TorchAO."""

from functools import lru_cache

import torch


@lru_cache
def _table(device, encode):
    # Build all 16-bit or 8-bit patterns once using PyTorch's CPU casts.
    if encode:
        words = torch.arange(65536, device="cpu", dtype=torch.int32).to(torch.int16)
        table = words.view(torch.bfloat16).to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        codes = torch.arange(256, device="cpu", dtype=torch.uint8)
        table = codes.view(torch.float8_e4m3fn).to(torch.bfloat16)
    return table.to(device)


def _convert(values, encode):
    table = _table(values.device, encode)
    bits = values.contiguous().view(torch.int16 if encode else torch.uint8).flatten()
    output = torch.empty_like(bits, dtype=table.dtype)
    # Limit the temporary int64 index to 8 MiB per shard.
    for part, result in zip(bits.split(1 << 20), output.split(1 << 20)):
        index = part.long()
        if encode:
            index = index.bitwise_and(0xFFFF)
        result.copy_(table[index])
    return output.reshape(values.shape)


def encode_bf16(values):
    return _convert(values, True).view(torch.float8_e4m3fn)


def decode_e4m3fn(values):
    return _convert(values, False)
