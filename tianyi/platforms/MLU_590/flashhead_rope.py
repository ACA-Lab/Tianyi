"""Evaluate FlashHead's rotary embedding in FP64 on the CPU."""

import torch


def rope_on_cpu(x, frequencies, grid_sizes):
    length, heads, half_dim = x.size(1), x.size(2), x.size(3) // 2
    spatial = half_dim // 3
    time_grid, height_grid, width_grid = (
        frequencies.detach()
        .cpu()
        .split((half_dim - 2 * spatial, spatial, spatial), dim=1)
    )
    grids = grid_sizes.tolist() if hasattr(grid_sizes, "tolist") else [grid_sizes]
    pairs = (
        x[0, :length]
        .to(device="cpu", dtype=torch.float64)
        .reshape(length, heads, -1, 2)
    )
    out = []
    for frames, height, width in grids:
        count = frames * height * width
        frequencies = torch.cat(
            (
                time_grid[:frames]
                .view(frames, 1, 1, -1)
                .expand(frames, height, width, -1),
                height_grid[:height]
                .view(1, height, 1, -1)
                .expand(frames, height, width, -1),
                width_grid[:width]
                .view(1, 1, width, -1)
                .expand(frames, height, width, -1),
            ),
            dim=-1,
        ).reshape(count, 1, -1)
        real, imag = torch.view_as_real(frequencies).unbind(dim=-1)
        signal_real, signal_imag = pairs.unbind(dim=-1)
        rotated = torch.stack(
            (
                signal_real * real - signal_imag * imag,
                signal_real * imag + signal_imag * real,
            ),
            dim=-1,
        ).flatten(2)
        out.append(torch.cat((rotated.to(device=x.device), x[0, count:])))
    return torch.stack(out).to(dtype=x.dtype)
