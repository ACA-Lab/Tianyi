"""Export the CPU square-root rounding used by the A100 KDPM2 schedule."""

from pathlib import Path
from zlib import compress

import numpy as np
import torch

if __name__ == "__main__":
    # Even powers of two reduce positive FP32 inputs to the interval [1, 4).
    values = torch.arange(0x3F800000, 0x40800000, dtype=torch.int32).view(torch.float32)
    rounded = values.sqrt().numpy().view(np.int32)
    nearest = np.sqrt(values.numpy().astype(np.float64)).astype(np.float32)
    delta = (rounded - nearest.view(np.int32)).astype(np.int8)
    Path("/outputs/a100-sqrt.bin").write_bytes(compress(delta.tobytes()))
