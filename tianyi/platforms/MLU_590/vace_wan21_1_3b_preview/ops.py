"""MLU operators for the original WanVace Preview backbone."""

import torch
from torch.nn import functional as F


def autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True):
    supported = dtype in (torch.float16, torch.bfloat16)
    return torch.autocast(
        "mlu",
        enabled=enabled and supported,
        dtype=dtype if supported else torch.bfloat16,
        cache_enabled=cache_enabled,
    )


def sinusoidal_embedding_1d(dim, position):
    half = dim // 2
    position_cpu = position.detach().cpu().to(torch.float64)
    angles = torch.outer(
        position_cpu, torch.pow(10000, -torch.arange(half).to(position_cpu).div(half))
    )
    return torch.cat([angles.cos(), angles.sin()], dim=1).to(
        device=position.device, dtype=torch.float32
    )


@autocast(enabled=False)
def rope_apply(x, grid_sizes, freqs):
    heads, pairs = x.size(2), x.size(3) // 2
    spatial = pairs // 3
    time, height, width = freqs.split((pairs - 2 * spatial, spatial, spatial), dim=1)
    rotated = []
    for index, (t, h, w) in enumerate(grid_sizes.tolist()):
        length = t * h * w
        values = x[index, :length].float().reshape(length, heads, -1, 2)
        phase = torch.cat(
            [
                time[:t].view(t, 1, 1, -1, 2).expand(t, h, w, -1, 2),
                height[:h].view(1, h, 1, -1, 2).expand(t, h, w, -1, 2),
                width[:w].view(1, 1, w, -1, 2).expand(t, h, w, -1, 2),
            ],
            dim=-2,
        ).reshape(length, 1, -1, 2)
        real = values[..., 0] * phase[..., 0] - values[..., 1] * phase[..., 1]
        imag = values[..., 0] * phase[..., 1] + values[..., 1] * phase[..., 0]
        tokens = torch.stack((real, imag), dim=-1).flatten(2)
        rotated.append(torch.cat((tokens, x[index, length:]), dim=0))
    return torch.stack(rotated).float()


def flash_attention(
    q, k, v, q_lens=None, k_lens=None, window_size=(-1, -1), dtype=torch.bfloat16
):
    if window_size != (-1, -1) or (
        q_lens is not None and any(int(length) != q.size(1) for length in q_lens)
    ):
        raise ValueError("WanVace Preview uses full attention with unpadded queries")
    output_dtype = q.dtype
    half = (torch.float16, torch.bfloat16)
    q = q if q.dtype in half else q.to(dtype)
    k = k if k.dtype in half else k.to(dtype)
    v = v if v.dtype in half else v.to(dtype)
    q, k = q.to(v.dtype), k.to(v.dtype)
    outputs = []
    for index in range(q.size(0)):
        length = k.size(1) if k_lens is None else int(k_lens[index])
        outputs.append(
            F.scaled_dot_product_attention(
                q[index : index + 1].transpose(1, 2),
                k[index : index + 1, :length].transpose(1, 2),
                v[index : index + 1, :length].transpose(1, 2),
            ).transpose(1, 2)
        )
    return torch.cat(outputs).to(output_dtype)
