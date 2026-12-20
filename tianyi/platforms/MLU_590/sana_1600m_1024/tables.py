"""Build Gemma 2 rotary values and exp2 rounding boundaries once on A100."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

CACHE = (
    Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    / "tianyi/a100-sana"
)
DIGESTS = {
    "cos": "3c39fd0a1b5928e5bf5e1e13e714ba09b6b725054e0324aacff2d6b1be8dfa98",
    "sin": "dab3bafd9def3618df15920c4ea30f95ec3260a38e66827b8832716b4d0146be",
    "expbf": "2ca2849542db91fefafab224b320fd5873d65b27c69439b084d2e813b3acbc66",
    "exp32": "8c1a6958892d76359991edacdf8bf9896cecae6e28892c19226a0561dbccc8bd",
}


def check(name, data):
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected {name} values. Generate the tables on an A100.")


@lru_cache(maxsize=4)
def load(name, device):
    data = bytearray((CACHE / f"{name}.bin").read_bytes())
    check(name, data)
    dtype = torch.bfloat16 if name in ("cos", "sin") else torch.float32
    return torch.frombuffer(data, dtype=dtype).to(device)


def exp2_boundaries(dtype):
    # Find the first FP32 input that rounds up to each representable output.
    if dtype == torch.bfloat16:
        codes = torch.arange(1, 0x3F81, device="cuda", dtype=torch.int32)
        low, high = (
            torch.full_like(codes, 0x34000000),
            torch.full_like(codes, 0x43200000),
        )
    else:
        codes = torch.arange(0x3F000001, 0x3F800001, device="cuda", dtype=torch.int32)
        low, high = torch.zeros_like(codes), torch.full_like(codes, 0x3F800000)
    for _ in range(31):
        mid = low + ((high - low) >> 1)
        bits = torch.exp2(-mid.view(torch.float32)).to(dtype).float().view(torch.int32)
        above = (bits >> 16 if dtype == torch.bfloat16 else bits) >= codes
        low = torch.where(above, mid, low)
        high = torch.where(above, high, mid)
    return -low.view(torch.float32)


def tables():
    inv = 1 / (10000 ** (torch.arange(0, 256, 2).float() / 256))
    pos = torch.arange(506, device="cuda", dtype=torch.float32)
    theta = (inv.cuda()[None, :, None] @ pos[None, None, :])[0].T
    yield "cos", theta.cos().bfloat16()
    yield "sin", theta.sin().bfloat16()
    yield "expbf", exp2_boundaries(torch.bfloat16)
    yield "exp32", exp2_boundaries(torch.float32)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, values in tables():
        data = values.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        check(name, data)
        (CACHE / f"{name}.bin").write_bytes(data)
