"""Build and validate the A100 math tables for ERNIE's prompt enhancer."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

DIGESTS = {
    "positive": "f4dafd824ec25a240f4730cde16e1969dd4fdc10e87b26adf3305f58f0309428",
    "rcp": "c408381446132e07fa5581e930dc33fb790bea7ec4276ef3621e322df2492a55",
    "lg0": "7fd9be9a924e40a0ee18ba20e7f5158135112947597c8dd86131d3d4d8f9dbfa",
    "ln0": "b4dfb243e41556a1dae9a761ea63a10ffcbbae9189f85893f96ddf8a3397baf8",
    "lg1": "b3e28f2ca8595aa7f02dfd6b91c130e699c7606af5e111fa8176bf0cf43e669c",
    "ln1": "05e1f341d5c69e64a782d893b81e80e7022f58b23dc41b1eb3c7a486e7fa217d",
    "lg2": "cf5bb817330bb504047704c107eca282cbb667b930e52ec48a8af737125627b8",
    "ln2": "c7e4eeca776c0d2902e5e60581b03a461e2d8579355aff3932a2fb4ea3c1bd8f",
    "lg3": "07d3e78edf3d248e26e249bf3275bbcc30fb55ad82e0adf58deb5fe3981cd52d",
    "ln3": "9c4275b027df0014c2c5f9d18eda0203a7b2c41bad3b04835aec7a6c201c5907",
    "lg4": "773dee9ec6091230eed57bf80acd8b16a7eece122cb1926f074914550d3726c4",
    "ln4": "3196ddbc91d6e4759641061f70fb6304137a468db942ac797242d23352681109",
    "lg5": "1106fe44d249b3ad64419199e4e292acd907f0fb00f582168a583e683e53d159",
    "ln5": "c9a31d67d68c27eff1082e2c1f937acc6b4c22d5e1d0fa76df6134fcd2ec84e2",
    "lg6": "7192320e7b5751f146ae90bcf7f3767df316f384fe371a0bbedf951b10a641cc",
    "ln6": "030a5fe322b70523efdcf74ae2de547bcdeb08a99a10e621746f933268e5851a",
    "lg7": "584b761cdff09071b4f2135ebadd3a49aa5ba1bc436629a572dc007412227a01",
    "ln7": "d09d29fa59099f9d35937d0877945565753c264cd925a5b7b05d986ee0965d46",
    "cos": "ba42443c02e520b635ef098c16f5293283560ebe94c20b6d500c2cd584f15a5e",
    "sin": "71d5ca0a2a3e8da21b7a88bdae1b8ebeef2dccc79118d6caab6f085c39b6ba8d",
    "neg": "b6d42fb034569057fc2af50bf139b98d64b2d6dfabebc6c34f863b9777a3ef1c",
    "exp2": "bdbc458bc96a5559701682ae84ea216de045c7c32b01af855e7d2c37561c20bb",
    "rsqrt": "218fc04d271773269367dedf4cff9ff719081b1218c3d67d248d8d6126040246",
}


def cache_dir():
    return (
        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        / "tianyi/a100-ernie"
    )


@lru_cache(maxsize=None)
def load(name):
    path = cache_dir() / f"{name}.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Invalid lookup table {path}")
    return torch.from_file(
        str(path), size=path.stat().st_size // 4, dtype=torch.float32
    )


def instruction(op):
    from torch.cuda.jiterator import _create_jit_fn

    return _create_jit_fn(
        "template <typename T> T "
        + op
        + '(T x) {float y; asm("'
        + op
        + '.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;}'
    )


def tables():
    x = torch.arange(1 << 24, dtype=torch.int32, device="cuda")
    yield "exp2", instruction("ex2")(-x.float() / (1 << 24))
    yield "rsqrt", torch.rsqrt((x + (127 << 23)).view(torch.float32))
    yield "positive", instruction("ex2")(x.float() / (1 << 24))
    x = x[: 1 << 23]
    yield "rcp", instruction("rcp")((x + (127 << 23)).view(torch.float32))
    log = instruction("lg2")
    for e in range(8):
        v = (x + ((127 + e) << 23)).view(torch.float32)
        yield f"lg{e}", log(v)
        yield f"ln{e}", torch.log(v)
    pos = torch.arange(4096, device="cuda").float().view(1, 1, -1)
    inv = 1.0 / (1e6 ** (torch.arange(0, 128, 2, device="cuda").float() / 128))
    freqs = (inv[None, :, None] @ pos).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    yield "cos", emb.cos()
    yield "sin", emb.sin()[..., :64]
    yield "neg", -emb.sin()[..., 64:]


if __name__ == "__main__":
    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    for name, values in tables():
        data = values.cpu().contiguous().numpy().tobytes()
        if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
            raise ValueError(
                f"Unexpected {name} values. Generate the tables on an A100."
            )
        (root / f"{name}.bin").write_bytes(data)
