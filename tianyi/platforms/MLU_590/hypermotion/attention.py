"""Apply HyperMotion rotary embeddings in complex128 before BF16 self-attention."""

import torch


def rotate(x, grids, frequencies, motion, spatial, dtype):
    # MLU590 has no complex128 multiply. Rotate one tile at a time on the host.
    _, length, heads, width = x.shape
    half = width // 2
    axis = half // 3
    temporal, vertical, horizontal = frequencies.split(
        (half - 2 * axis, axis, axis), dim=1
    )
    scale = 1 + float(spatial) * float(motion)
    low = slice(int(axis * 0.7), axis)
    output = torch.empty_like(x, dtype=dtype, memory_format=torch.contiguous_format)
    for batch, (frames, height, columns) in enumerate(grids):
        if frames * height * columns != length:
            raise ValueError("HyperMotion self-attention requires unpadded inputs")
        for start in range(0, length, 1024):
            end = min(start + 1024, length)
            index = torch.arange(start, end)
            t = temporal[index // (height * columns)]
            y = vertical[(index // columns) % height]
            z = horizontal[index % columns]
            y[:, low] *= scale
            z[:, low] *= scale
            phase = torch.cat((t, y, z), dim=-1).unsqueeze(1)
            tile = x[batch, start:end].cpu().float().reshape(-1, heads, half, 2)
            rotated = torch.view_as_complex(tile) * phase
            output[batch, start:end].copy_(
                torch.view_as_real(rotated).flatten(2).to(dtype)
            )
    return output


def self_attention(q, k, v, grid_sizes, lengths, frequencies, motion, spatial, dtype):
    if any(size != q.shape[1] for size in lengths.tolist()):
        raise ValueError("HyperMotion expects the same number of tokens per video")
    grids = grid_sizes.tolist()
    query = rotate(q, grids, frequencies, motion, spatial, dtype)
    key = rotate(k, grids, frequencies, motion, spatial, dtype)
    q, k, v = (x.bfloat16().transpose(1, 2) for x in (query, key, v.to(dtype)))
    output = torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default(
        q,
        k,
        v,
        attn_bias=None,
        dropout_p=0.0,
        is_causal=False,
        return_debug_mask=False,
        scale=None,
    )[0]
    return output.transpose(1, 2).contiguous().to(dtype)
