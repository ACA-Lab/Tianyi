"""MLU attention and trilinear sampling for 3DTopia-XL."""

import functools

import torch
import torch.nn.functional as F

unbind = torch.unbind


def memory_efficient_attention(q, k, v, attn_bias=None):
    assert q.device.type == k.device.type == v.device.type == "mlu"
    assert q.ndim == k.ndim == v.ndim == 4
    # xFormers input: [batch, sequence, heads, head_dim].
    q, k, v = (x.permute(0, 2, 1, 3) for x in (q, k, v))
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
    return result.permute(0, 2, 1, 3).contiguous()


def install_3d_zeros_grid_sample():
    original = F.grid_sample

    @functools.wraps(original)
    def grid_sample(
        input, grid, mode="bilinear", padding_mode="zeros", align_corners=None
    ):
        if (
            input.device.type == "mlu"
            and input.ndim == 5
            and mode == "bilinear"
            and padding_mode == "zeros"
            and align_corners is True
        ):
            depth, height, width = input.shape[-3:]
            factors = grid.new_tensor(
                ((width - 1) / width, (height - 1) / height, (depth - 1) / depth)
            )
            return original(
                input,
                grid * factors,
                mode=mode,
                padding_mode="zeros",
                align_corners=False,
            )
        return original(
            input,
            grid,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )

    F.grid_sample = grid_sample
