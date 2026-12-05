"""Device operations used by the official VBench I2V judges on MLU590."""

from collections import OrderedDict
from hashlib import sha256

import torch
from torch.nn.functional import grid_sample

AMT_SHA256 = "07e7e03405c213fe4405678db9b42d05671e48c56faf6a441b99bb0047d3cf77"


def sample_grid(input, grid, *, align_corners, padding_mode):
    if input.device.type == "mlu" and align_corners and padding_mode == "border":
        # Rescale the normalized grid so both conventions address the same pixels.
        scale = grid.new_tensor(
            [(size - 1) / size for size in reversed(input.shape[2:])]
        )
        return grid_sample(input, grid.clamp(-1, 1) * scale, align_corners=False)
    return grid_sample(
        input, grid, align_corners=align_corners, padding_mode=padding_mode
    )


def load_amt_checkpoint(path):
    # Only the pinned AMT state uses the historical typing.OrderedDict alias.
    with open(path, "rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != AMT_SHA256:
            raise ValueError("Unexpected VBench AMT checkpoint contents")
        file.seek(0)
        with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
            return torch.load(file, map_location="cpu", weights_only=True)
