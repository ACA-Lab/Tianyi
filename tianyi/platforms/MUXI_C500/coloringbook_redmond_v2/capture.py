"""Record the CPU square-root rounding used by the A100 Euler scheduler."""

import zlib
from pathlib import Path

import torch

if __name__ == "__main__":
    # The two exponent parities cover all normal FP32 inputs up to powers of four.
    values = torch.arange(127 << 23, 129 << 23, dtype=torch.int32).view(torch.float32)
    rounded = values.sqrt().view(torch.int32)
    reference = values.double().sqrt().float().view(torch.int32)
    offsets = (rounded - reference).char().numpy()
    Path("/outputs/euler-sqrt.z").write_bytes(zlib.compress(offsets.tobytes()))
