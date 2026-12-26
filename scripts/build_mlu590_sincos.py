"""Build the shared MLU590 noise tables once on an A100 with CUDA 12.4."""

import argparse
import hashlib
import math
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.cuda.jiterator import _create_jit_fn

from tianyi.platforms.MLU_590.a100_noise import DIGESTS, EXPONENTS, cache_directory


def encode(values):
    bits = values.view(np.int32)
    indices = np.flatnonzero(np.diff(bits)) + 1
    indices = np.insert(indices.astype(np.int32), 0, 0)
    changes = np.stack((indices, bits[indices]))
    return np.diff(changes, axis=1, prepend=np.int32(0))


def build(directory):
    if "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Build these tables on an A100 with CUDA 12.4.")
    directory.mkdir(parents=True, exist_ok=True)
    # SDXL also projects its size and crop coordinates at width 256.
    for width in (256, 320, 1920, 3072):
        half = width // 2
        index = torch.arange(half, device="cuda", dtype=torch.float32)
        frequencies = torch.exp((-math.log(10000) * index) / half)
        path = directory / f"freq{width}.f32"
        path.write_bytes(frequencies.cpu().numpy().tobytes())
        print(path)

    # LTXV divides the rotary channels evenly across time, height and width.
    for width in (2048, 4096):
        positions = torch.linspace(0, 1, width // 6, device="cuda", dtype=torch.float32)
        grid = 10000.0**positions * math.pi / 2
        (directory / f"ltxv{width}.f32").write_bytes(grid.cpu().numpy().tobytes())

    mantissa = torch.arange(1 << 23, device="cuda", dtype=torch.int32)
    for name, expected in DIGESTS.items():
        trig = _create_jit_fn(
            f"template <typename T> T fast_{name}(T x) {{ return __{name}f(x); }}"
        )
        data = bytearray()
        checksum = hashlib.sha256()
        for exponent in EXPONENTS:
            angle = (mantissa + ((exponent + 127) << 23)).view(torch.float32)
            block = encode(trig(angle).cpu().numpy())
            checksum.update(block)
            data.extend(zlib.compress(block, level=1))
        if checksum.hexdigest() != expected:
            raise RuntimeError(
                f"A100 {name} values differ from the CUDA 12.4 reference"
            )
        path = directory / f"{name}.raw"
        path.write_bytes(data)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=cache_directory())
    build(parser.parse_args().output_dir)
