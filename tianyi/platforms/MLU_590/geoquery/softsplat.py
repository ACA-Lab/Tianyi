"""Warp reference features using bilinear weights on MLU590."""

import torch


def softsplat(
    tenIn: torch.Tensor, tenFlow: torch.Tensor, tenMetric: torch.Tensor, strMode: str
) -> torch.Tensor:
    if strMode != "soft":
        raise ValueError(f"Expected soft mode, got {strMode}")
    if not (tenIn.device.type == tenFlow.device.type == tenMetric.device.type == "mlu"):
        raise RuntimeError("softsplat numerical tensors must stay on MLU")
    batch, channels, height, width = tenIn.shape
    assert tenFlow.shape == (batch, 2, height, width)
    assert tenMetric.shape == (batch, 1, height, width)

    x_grid = torch.arange(width, device=tenIn.device, dtype=torch.float32)[
        None, None, :
    ]
    y_grid = torch.arange(height, device=tenIn.device, dtype=torch.float32)[
        None, :, None
    ]
    dest_x = x_grid + tenFlow[:, 0].float()
    dest_y = y_grid + tenFlow[:, 1].float()
    finite = torch.isfinite(dest_x) & torch.isfinite(dest_y)
    dest_x = torch.where(finite, dest_x, torch.full_like(dest_x, -1e9))
    dest_y = torch.where(finite, dest_y, torch.full_like(dest_y, -1e9))
    x0 = torch.floor(dest_x)
    y0 = torch.floor(dest_y)
    fx = dest_x - x0
    fy = dest_y - y0
    metric = tenMetric.float().exp()
    weighted = torch.cat([tenIn.float() * metric, metric], dim=1).flatten(2)
    out = torch.zeros(
        batch, channels + 1, height * width, device=tenIn.device, dtype=torch.float32
    )

    for dx, dy, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        xi = x0 + dx
        yi = y0 + dy
        valid = finite & (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        indices = (
            yi.clamp(0, height - 1).long() * width + xi.clamp(0, width - 1).long()
        ).flatten(1)
        contribution = weighted * (weight * valid).flatten(1).unsqueeze(1)
        out.scatter_add_(
            2, indices.unsqueeze(1).expand(-1, channels + 1, -1), contribution
        )
    out = out.view(batch, channels + 1, height, width)
    return out[:, :-1] / (out[:, -1:] + 1e-7)
