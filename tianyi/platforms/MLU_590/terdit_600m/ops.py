"""TerDiT operators for the MLU590 runtime."""

import torch
import torch.nn.functional as F


class RMSNorm(torch.nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        weight = (
            torch.nn.Parameter(torch.ones(self.normalized_shape))
            if elementwise_affine
            else None
        )
        self.register_parameter("weight", weight)

    def forward(self, value):
        dims = tuple(range(-len(self.normalized_shape), 0))
        x = value.float()
        normalized = (
            x * torch.rsqrt(x.square().mean(dim=dims, keepdim=True) + self.eps)
        ).to(value.dtype)
        return normalized if self.weight is None else normalized * self.weight


def apply_rotary_emb(query, key, freqs_cis):
    # The original complex phase table is computed on CPU and stored as real pairs.
    cos, sin = freqs_cis[None, :, None].unbind(-1)

    def rotate(value):
        real, imag = value.float().reshape(*value.shape[:-1], -1, 2).unbind(-1)
        return (
            torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
            .flatten(3)
            .to(value.dtype)
        )

    return rotate(query), rotate(key)


def flash_attn_func(query, key, value, dropout_p=0.0, causal=False):
    groups = query.size(2) // key.size(2)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=2)
        value = value.repeat_interleave(groups, dim=2)
    with torch.backends.mlu.sdp_kernel(
        enable_flash=True, enable_math=False, enable_mem_efficient=False
    ):
        output = F.scaled_dot_product_attention(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            dropout_p=dropout_p,
            is_causal=causal,
        )
    return output.transpose(1, 2)
