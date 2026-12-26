"""Generate the A100 math tables used by Wan on MLU590."""

import argparse
import hashlib
import os
from pathlib import Path

import torch


def tables():
    from torch.cuda.jiterator import _create_jit_fn

    fast_exp = _create_jit_fn(
        'template <typename T> T ex2(T x) {float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;}'
    )
    x = torch.arange(1 << 24, dtype=torch.int32, device="cuda")
    yield "exp2", fast_exp(-x.float() / (1 << 24))
    yield "positive", fast_exp(x[: 1 << 18].float() / (1 << 23))
    yield "rsqrt", torch.rsqrt((x + (127 << 23)).view(torch.float32))
    bits = x[:65536].to(torch.int16).view(torch.bfloat16)
    yield (
        "gelu",
        torch.nn.functional.gelu(
            bits.masked_fill(~bits.isfinite(), 0), approximate="tanh"
        ),
    )


DIGESTS = {
    "exp2": "bdbc458bc96a5559701682ae84ea216de045c7c32b01af855e7d2c37561c20bb",
    "gelu": "01402dcb7fba1df72143850683ab926898d1f634648de0585a21319355e11b75",
    "positive": "83da452aa0dac6fdc0f0d33b772c20ba105fbb805ef340217f7f198486282b98",
    "rsqrt": "218fc04d271773269367dedf4cff9ff719081b1218c3d67d248d8d6126040246",
}


def cache_dir():
    return (
        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        / "tianyi/a100-wan"
    )


def load_table(name, dtype=torch.float32):
    path = cache_dir() / f"{name}.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Invalid A100 math table {path}")
    return torch.from_file(
        str(path), size=path.stat().st_size // dtype.itemsize, dtype=dtype
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cache_dir())
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables():
        data = table.cpu().view(torch.uint8).numpy().tobytes()
        if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
            raise ValueError(
                f"Unexpected {name} values. Generate the tables on an A100."
            )
        (directory / f"{name}.bin").write_bytes(data)
