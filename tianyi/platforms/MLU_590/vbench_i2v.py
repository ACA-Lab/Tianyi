"""Device operations used by the official VBench I2V judges on MLU590."""

import os
from collections import OrderedDict
from hashlib import sha256
from itertools import product

import torch
from torch.nn.functional import grid_sample

AMT_SHA256 = "07e7e03405c213fe4405678db9b42d05671e48c56faf6a441b99bb0047d3cf77"


def _neighbors(coord, size):
    pixel = ((coord + 1) * (size - 1) / 2).clamp(0, size - 1)
    lower = pixel.floor()
    fraction = (pixel - lower).unsqueeze(1)
    index = lower.long()
    return (index, 1 - fraction), ((index + 1).clamp(max=size - 1), fraction)


def _gather_border(input, grid):
    """CoTracker samples both 2D feature maps and 3D video volumes."""
    batch, channels, *sizes = input.shape
    flat = input.flatten(2)
    # Grid coordinates are x, y, z. Visit corners with x changing fastest.
    axes = [_neighbors(grid[..., -i], size) for i, size in enumerate(sizes, start=1)]
    result = None
    for corner in product(*axes):
        offset = corner[0][0]
        for size, (index, _) in zip(sizes[1:], corner[1:]):
            offset = offset * size + index
        indices = offset.reshape(batch, 1, -1).expand(-1, channels, -1)
        term = flat.gather(2, indices).reshape(batch, channels, *grid.shape[1:-1])
        for _, weight in reversed(corner):
            term = term * weight
        result = term if result is None else result + term
    return result


def _sample_frames(features, grid):
    # CoTracker queries whole frames. Keep its original 2D interpolation.
    batch, channels, frames, _, _ = features.shape
    points = grid.reshape(batch, -1, 3)
    time = (points[..., 2] + 1) * ((frames - 1) / 2)
    indices = time.round()
    if (
        (time - indices).abs().max().item() > 1e-4
        or indices.min() < 0
        or indices.max() >= frames
    ):
        raise ValueError("CoTracker expected an integer frame index")

    output = features.new_empty((batch, channels, points.shape[1]))
    for b in range(batch):
        for index in indices[b].unique().tolist():
            mask = indices[b] == index
            xy = points[b, mask, :2].reshape(1, 1, -1, 2)
            plane = features[b : b + 1, :, int(index)]
            sample = grid_sample(plane, xy.clamp(-1, 1), align_corners=True)
            output[b, :, mask] = sample.reshape(channels, -1)
    return output.reshape(batch, channels, *grid.shape[1:-1])


def sample_grid(input, grid, *, align_corners, padding_mode):
    if input.device.type == "mlu" and align_corners and padding_mode == "border":
        if os.environ.get("TIANYI_VBENCH_CPU_BORDER") == "1":
            return grid_sample(
                input.cpu(), grid.cpu(), padding_mode="border", align_corners=True
            ).to(input.device)
        if input.ndim == 4 and os.environ.get("TIANYI_VBENCH_CLAMP_4D") == "1":
            return grid_sample(input, grid.clamp(-1, 1), align_corners=True)
        if os.environ.get("TIANYI_VBENCH_SPLIT_TIME") == "1":
            if input.ndim == 5:
                return _sample_frames(input, grid)
            return grid_sample(input, grid.clamp(-1, 1), align_corners=True)
        if os.environ.get("TIANYI_VBENCH_GATHER") == "1" or (
            input.ndim == 5 and os.environ.get("TIANYI_VBENCH_GATHER_5D") == "1"
        ):
            return _gather_border(input, grid)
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
