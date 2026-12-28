"""WanVideoWrapper rotary embeddings and CLIP projection for Ascend."""

from functools import lru_cache

import torch
from torch.nn.functional import layer_norm

from tianyi.platforms.Ascend_910B.split_rope import rotate, split_table


@lru_cache(maxsize=1)
def _rotary_table(freqs, grid, device):
    frames, height, width = grid
    channels = freqs.shape[1]
    spatial = channels // 3
    time, row, col = freqs.split((channels - 2 * spatial, spatial, spatial), dim=1)
    table = torch.cat(
        [
            time[:frames, None, None].expand(*grid, -1),
            row[None, :height, None].expand(*grid, -1),
            col[None, None, :width].expand(*grid, -1),
        ],
        dim=-1,
    )
    return split_table(table.reshape(-1, 1, channels), device)


@torch.autocast("npu", enabled=False)
def rope_apply(x, grid_sizes, freqs):
    grid = tuple(grid_sizes[0].tolist())
    return rotate(x, _rotary_table(freqs, grid, x.device))


def _normalize(norm, x):
    with torch.autocast("npu", enabled=False):
        return layer_norm(
            x.float(),
            norm.normalized_shape,
            norm.weight.float(),
            norm.bias.float(),
            norm.eps,
        )


def image_projection(proj, x):
    # CUDA AMP runs these two LayerNorms in FP32 and the linears in BF16.
    x = _normalize(proj[0], x)
    for index in (1, 2, 3):
        x = proj[index](x)
    return _normalize(proj[4], x)
