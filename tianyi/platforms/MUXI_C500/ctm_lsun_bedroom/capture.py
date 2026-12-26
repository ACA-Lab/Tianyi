"""Export the A100 rounding offsets used by CTM's one-step sampler."""

import argparse
import json
import math
import zlib
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def flash_math(values, results, reciprocal: tl.constexpr):
    indices = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(values + indices)
    if reciprocal:
        y = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        y = tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    tl.store(results + indices, y)


def interval(exponent, count=1):
    start = (exponent + 127) << 23
    return torch.arange(
        start, start + (count << 23), dtype=torch.int32, device="cuda"
    ).view(torch.float32)


def delta(value, reference):
    return value.view(torch.int32) - reference.float().view(torch.int32)


def activation(x, name):
    if name in ("sin", "cos"):
        function = torch.sin if name == "sin" else torch.cos
        return delta(function(x), function(x.double()))
    if name == "neg":
        x = -x
    return delta(torch.nn.functional.silu(x), x / (1 + torch.exp(-x.double()).float()))


def attention(x, name, exponent):
    reciprocal = name == "ex2" and exponent == 7
    if reciprocal:
        x = x / 128
    elif name == "ex2":
        x = -x
    y = torch.empty_like(x)
    flash_math[(x.numel() // 256,)](x, y, reciprocal)
    reference = x.double().reciprocal() if reciprocal else torch.exp2(x.double())
    offsets = delta(y, reference)
    offsets[x < -125] = 0
    return offsets


def write_table(file, exponents, compute):
    chunks = []
    with file.open("wb") as stream:
        for exponent in exponents:
            offsets = compute(interval(exponent), file.stem, exponent)
            low, high = offsets.min().item(), offsets.max().item()
            chunk = zlib.compress(offsets.char().cpu().numpy().tobytes(), 1)
            stream.write(chunk)
            chunks.append([exponent, low, high, len(chunk)])
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    tables = output / "r1897t"
    tables.mkdir(parents=True, exist_ok=True)
    trig = []
    for name in ("cos", "sin", "pos", "neg"):
        exponents = range(-4, 11) if name in ("cos", "sin") else range(-14, 5)
        rows = write_table(
            tables / f"{name}.z", exponents, lambda x, key, _: activation(x, key)
        )
        trig.extend([[name, *row] for row in rows])
    (tables / "record.json").write_text(json.dumps(trig))
    for name, exponents in (("ex2", range(-26, 8)), ("pos", range(-27, -9))):
        rows = write_table(output / f"{name}.z", exponents, attention)
        (output / f"{name}.json").write_text(json.dumps(rows))
    x = interval(0, 2)
    delta(torch.rsqrt(x), torch.rsqrt(x.double())).char().cpu().numpy().tofile(
        output / "rsqrt.raw"
    )
    frequencies = {}
    for size in (32, 64, 128, 256, 512, 1024):
        logs = -math.log(10000) * torch.arange(size, dtype=torch.float32) / size
        frequencies[size] = delta(logs.exp(), logs.double().exp()).tolist()
    (output / "exp.json").write_text(json.dumps(frequencies))


if __name__ == "__main__":
    main()
