import torch
from torch.autograd.function import once_differentiable

ROWS = 16


def _pages(attr, rast, tri):
    views, height, width, _ = rast.shape
    vertices, channels = attr.shape[-2:]
    tables = attr.view(-1, channels)
    for view in range(views):
        offset = vertices * view if attr.ndim == 3 and attr.shape[0] != 1 else 0
        for start in range(0, height, ROWS):
            target = (view, slice(start, start + ROWS))
            raw = rast[target].reshape(-1, 4)
            face = raw[:, 3].to(torch.int32) - 1
            covered = (face >= 0) & (face < len(tri))
            corners = tri.index_select(0, face.clamp(0, len(tri) - 1)) + offset
            a0, a1, a2 = (
                tables.index_select(0, corners.flatten())
                .reshape(-1, 3, channels)
                .unbind(1)
            )
            u, v = torch.where(covered[:, None], raw[:, :2], 0).unbind(-1)
            yield (
                target,
                covered,
                corners,
                (a0, a1, a2),
                (u, v, (torch.ones_like(u) - u) - v),
            )


class _Interpolate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attr, rast, tri):
        output = attr.new_zeros((*rast.shape[:3], attr.shape[-1]))
        if len(tri) and rast.numel():
            for target, covered, _, (a0, a1, a2), (u, v, w) in _pages(attr, rast, tri):
                values = u[:, None] * a0 + v[:, None] * a1 + w[:, None] * a2
                output[target].copy_(
                    torch.where(covered[:, None], values, 0).view_as(output[target])
                )
        ctx.save_for_backward(attr, rast, tri)
        return output, attr.new_empty((*rast.shape[:3], 0))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _grad_da):
        attr, rast, tri = ctx.saved_tensors
        channels = attr.shape[-1]
        attr_grad = torch.zeros_like(attr)
        rast_grad = torch.zeros_like(rast)
        if len(tri) and rast.numel() and grad is not None:
            for target, covered, corners, (a0, a1, a2), bary in _pages(attr, rast, tri):
                incoming = grad[target].reshape(-1, channels)
                incoming = torch.where(covered[:, None], incoming, 0)
                bary = torch.stack(bary, dim=1)
                updates = incoming[:, None, :] * bary[..., None]
                attr_grad.view(-1, channels).index_add_(
                    0, corners.flatten(), updates.view(-1, channels)
                )
                du = ((a0 - a2) * incoming).sum(dim=-1)
                dv = ((a1 - a2) * incoming).sum(dim=-1)
                uv = torch.where(covered[:, None], torch.stack((du, dv), dim=-1), 0)
                destination = rast_grad[target][..., :2]
                destination.copy_(uv.view_as(destination))
        return attr_grad, rast_grad, None


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    """Return contiguous attribute values and a zero-width image derivative tensor."""
    if diff_attrs is not None and not (
        isinstance(diff_attrs, (tuple, list)) and len(diff_attrs) == 0
    ):
        raise ValueError("UP2You interpolation requires diff_attrs=None")
    if (
        attr.ndim not in (2, 3)
        or not attr.shape[-1]
        or rast.ndim != 4
        or rast.shape[-1] != 4
        or tri.ndim != 2
        or tri.shape[-1] != 3
        or (attr.ndim == 3 and attr.shape[0] not in (1, rast.shape[0]))
    ):
        raise ValueError("Invalid attributes, raster or triangle shape")
    if (
        attr.dtype != torch.float32
        or rast.dtype != torch.float32
        or tri.dtype != torch.int32
    ):
        raise TypeError("Expected FP32 attributes and raster and int32 triangles")
    if attr.device.type not in ("cpu", "mlu") or any(
        operand.device != attr.device or not operand.is_contiguous()
        for operand in (attr, rast, tri)
    ):
        raise ValueError("Expected contiguous tensors on a single CPU or MLU device")
    if (
        len(tri) >= 2**24
        or attr.numel() // attr.shape[-1] >= 2**31
        or 3 * ROWS * rast.shape[2] >= 2**31
        or (len(tri) and not attr.shape[-2])
    ):
        raise ValueError(
            "Inputs exceed the supported source face or vertex-index range"
        )
    return _Interpolate.apply(attr, rast, tri)
