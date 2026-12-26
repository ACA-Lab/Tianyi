"""Stream the rotary embeddings for both Wan-Fun guidance branches."""

from functools import lru_cache

from .wan_rotary import phases
from .wan_rotary_stream import streamed_rotation


def grid_rotation(*, fp16=False):
    rotate = streamed_rotation(fp16=fp16)

    @lru_cache(maxsize=2)
    def batch_phases(freqs, grid, batch):
        phase = phases(freqs, *grid)
        return phase.repeat(batch, 1, 1) if batch > 1 else phase

    def apply(x, grid_sizes, freqs):
        grids = grid_sizes.tolist()
        if any(grid != grids[0] for grid in grids):
            raise ValueError("Both guidance branches must use the same video grid")
        phase = batch_phases(freqs, tuple(grids[0]), x.shape[0])
        flat = x.contiguous().flatten(0, 1).unsqueeze(0)
        return rotate(flat, phase, 4096).view_as(x)

    return apply
