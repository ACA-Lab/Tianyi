"""Export the A100 reciprocal square root rounding offsets used by F-Lite."""

from pathlib import Path

import numpy as np
import torch

from tianyi.platforms.MUXI_C500.aim_base.capture import offsets

if __name__ == "__main__":
    folder = Path("/outputs/ctm")
    folder.mkdir(exist_ok=True)
    table = offsets(127 << 23, 1 << 24, torch.rsqrt, lambda x: 1 / np.sqrt(x))
    table.tofile(folder / "rsqrt.raw")
