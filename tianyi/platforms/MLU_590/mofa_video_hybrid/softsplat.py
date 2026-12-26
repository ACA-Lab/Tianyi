"""Average forward-warped features with bilinear weights on MLU."""

import torch


def softsplat(tenIn, tenFlow, tenMetric, strMode):
    if strMode != "avg" or tenMetric is not None:
        raise ValueError("MOFA uses average soft splatting")

    batch, channels, height, width = tenIn.shape
    x = torch.arange(width, device=tenIn.device, dtype=torch.float32) + tenFlow[:, 0]
    y = (
        torch.arange(height, device=tenIn.device, dtype=torch.float32)[:, None]
        + tenFlow[:, 1]
    )
    finite = torch.isfinite(x) & torch.isfinite(y)
    x = x.masked_fill(~finite, 0)
    y = y.masked_fill(~finite, 0)
    left, top = x.floor(), y.floor()
    right, bottom = left + 1, top + 1

    # Splat a channel of ones alongside the features to accumulate weights.
    source = torch.cat(
        [tenIn, tenIn.new_ones((batch, 1, height, width))], dim=1
    ).flatten(2)
    out = torch.zeros_like(source)
    for col, row, weight in (
        (left, top, (right - x) * (bottom - y)),
        (right, top, (x - left) * (bottom - y)),
        (left, bottom, (right - x) * (y - top)),
        (right, bottom, (x - left) * (y - top)),
    ):
        valid = finite & (col >= 0) & (col < width) & (row >= 0) & (row < height)
        index = row.clamp(0, height - 1).long() * width + col.clamp(0, width - 1).long()
        values = source * weight.masked_fill(~valid, 0).reshape(batch, 1, -1)
        out.scatter_add_(2, index.reshape(batch, 1, -1).expand_as(source), values)
    result = out[:, :channels] / (out[:, channels:] + 1e-7)
    return result.view_as(tenIn)
