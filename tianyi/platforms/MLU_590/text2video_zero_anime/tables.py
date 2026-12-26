"""Build the FP16 activation tables once on an A100."""

import hashlib
from functools import lru_cache

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import cache_directory

DIGESTS = {
    "gelu": "2f80c24c4af165ca273e028c700bd848cf80a3a1d80a6b2815c4d48c6f939b7c",
    "silu": "55aa2ea3b4195c41bdfb9b8f310f882ca9ab27e093918d6181b54e9d01d173f0",
}


def check(name, data):
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected FP16 {name} table. Generate it on an A100.")


@lru_cache(maxsize=2)
def table(name):
    data = bytearray((cache_directory() / f"{name}-fp16.bin").read_bytes())
    check(name, data)
    return torch.frombuffer(data, dtype=torch.float16)


def activate(name, hidden):
    bits = hidden.cpu().contiguous().view(torch.int16).long()
    return table(name)[bits & 65535].to(hidden.device)


if __name__ == "__main__":
    cache_directory().mkdir(parents=True, exist_ok=True)
    bits = torch.arange(65536, device="cuda", dtype=torch.int32)
    values = bits.short().view(torch.float16)
    values.masked_fill_(~values.isfinite(), 0)
    for name, fn in (("gelu", F.gelu), ("silu", F.silu)):
        data = fn(values).cpu().numpy().tobytes()
        check(name, data)
        (cache_directory() / f"{name}-fp16.bin").write_bytes(data)
