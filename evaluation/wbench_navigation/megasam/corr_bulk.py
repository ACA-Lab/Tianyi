import torch

QUERY_SHAPE = (42, 72)
LEVEL_SHAPES = ((42, 72), (21, 36), (10, 18), (5, 9))
RADIUS = 3
WINDOW = 2 * RADIUS + 1
QUERY_TILE = 256
# Nearest float32 values on either side inside the range where every native
# floor(x) - radius + i is defined as an int32, for i from 0 through 7.
SAFE_FP32_COORD = 2147483520.0


@torch.no_grad()
def corr_index_forward(volume, coords, radius):
    if type(radius) is not int or radius != RADIUS:
        raise ValueError("MegaSAM requires a correlation radius of 3")
    if (
        volume.ndim != 5
        or tuple(volume.shape[1:3]) != QUERY_SHAPE
        or tuple(volume.shape[3:]) not in LEVEL_SHAPES
        or volume.shape[0] < 1
        or coords.shape != (volume.shape[0], 2, *QUERY_SHAPE)
    ):
        raise ValueError("Unexpected correlation shape")
    if (
        volume.dtype != torch.float16
        or coords.dtype != torch.float32
        or volume.device != coords.device
        or not volume.is_contiguous()
        or not coords.is_contiguous()
    ):
        raise ValueError(
            "Corr requires contiguous same-device FP16 volume and FP32 coords"
        )
    if not ((coords >= -SAFE_FP32_COORD) & (coords <= SAFE_FP32_COORD)).all().item():
        raise ValueError(
            "Coordinate outside the defined native int32 floor-and-offset domain"
        )

    edges, qh, qw, h, w = volume.shape
    queries = qh * qw
    volume_rows = volume.view(edges, queries, h * w)
    xy = coords.view(edges, 2, queries)
    output = torch.empty(
        (edges, WINDOW, WINDOW, qh, qw), dtype=volume.dtype, device=volume.device
    )
    output_rows = output.view(edges, WINDOW * WINDOW, queries)
    axis = torch.arange(WINDOW, dtype=torch.int64, device=volume.device) - RADIUS
    x_offsets = axis.repeat_interleave(WINDOW)
    y_offsets = axis.repeat(WINDOW)

    # Tile only the independent query axis. Preserve accumulation order per FP16 bin.
    for first in range(0, edges, 16):
        last = min(first + 16, edges)
        rows = volume_rows[first:last].reshape(-1, h * w)
        x, y = [q.reshape(-1) for q in xy[first:last].unbind(1)]
        xf, yf = x.floor(), y.floor()
        dx, dy = (x - xf).unsqueeze(1), (y - yf).unsqueeze(1)
        x0 = xf.to(torch.int64).unsqueeze(1) + x_offsets
        y0 = yf.to(torch.int64).unsqueeze(1) + y_offsets
        acc = torch.zeros(
            (x.numel(), WINDOW * WINDOW), dtype=volume.dtype, device=volume.device
        )
        # The source iterates i (x) outside j (y). Each tap considered
        # here is one of those source visits to this output lane.
        taps = (
            (0, 0, 1.0 - dx, 1.0 - dy),
            (0, 1, 1.0 - dx, dy),
            (1, 0, dx, 1.0 - dy),
            (1, 1, dx, dy),
        )
        for sx, sy, wx, wy in taps:
            ix, iy = x0 + sx, y0 + sy
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            indices = torch.where(valid, iy * w + ix, 0)
            sample = torch.where(valid, rows.gather(1, indices), 0)
            weight = (wx * wy).to(torch.float16)
            product = sample * weight
            updated = acc + product
            acc = torch.where(valid, updated, acc)
        output_rows[first:last].copy_(
            acc.view(last - first, queries, 49).transpose(1, 2)
        )
    return (output,)
