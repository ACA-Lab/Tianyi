"""Generate FP16 GELU and FP32 reciprocal square roots once on an A100."""

import hashlib
import os
from pathlib import Path

import torch
from torch.nn import functional as F

CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "tianyi"
GELU = CACHE / "a100-fp16/gelu.bin"
# ERNIE uses the same FP32 domain.
RSQRT = CACHE / "a100-ernie/rsqrt.bin"
DIGESTS = {
    GELU: "f68fd8e44916d423964678ecf5cd419f14fa69ecff1ca5a42f2c81ff31d94608",
    RSQRT: "218fc04d271773269367dedf4cff9ff719081b1218c3d67d248d8d6126040246",
}


def check(path, data):
    if hashlib.sha256(data).hexdigest() != DIGESTS[path]:
        raise ValueError(f"Unexpected values in {path}. Build the tables on an A100.")


def load(path, dtype, device):
    data = bytearray(path.read_bytes())
    check(path, data)
    return torch.frombuffer(data, dtype=dtype).to(device)


def save(path, values):
    data = values.cpu().numpy().tobytes()
    check(path, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


if __name__ == "__main__":
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    save(GELU, F.gelu(bits.view(torch.float16)))
    if RSQRT.exists():
        check(RSQRT, RSQRT.read_bytes())
    else:
        bits = torch.arange(127 << 23, 129 << 23, device="cuda", dtype=torch.int32)
        save(RSQRT, torch.rsqrt(bits.view(torch.float32)))
