"""Narrow substitutes for the sealed single-rank Kairos DMD execution."""

import torch
from torch import nn
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500.kairos_math import (
    gated_delta_rule,
    windowed_attention,
)


def unsupported(*args, **kwargs):
    raise RuntimeError(
        "Frozen M000030 path does not use packed tokens, caches or training"
    )


class UnusedSequenceCache:
    from_legacy_cache = staticmethod(unsupported)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, elementwise_affine=True, **kwargs):
        super().__init__()
        self.eps = eps
        self.weight = (
            nn.Parameter(torch.ones(hidden_size, **kwargs))
            if elementwise_affine
            else None
        )

    def forward(self, x):
        wide = x.float()
        out = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + self.eps)
        return (out if self.weight is None else out * self.weight.float()).to(x.dtype)


class FusedRMSNormGated(RMSNorm):
    def forward(self, x, g):
        wide = x.float()
        out = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            out = out * self.weight.float()
        return (out * F.silu(g.float())).to(x.dtype)


class ShortConvolution(nn.Conv1d):
    """Preserve original parameter names, tap order, FP32 sum and SiLU."""

    def __init__(
        self,
        hidden_size,
        kernel_size=4,
        bias=False,
        activation="silu",
        tp_num_splits=1,
        tp_group=None,
        **kwargs,
    ):
        if kernel_size != 4 or activation != "silu" or bias or tp_num_splits != 1:
            raise ValueError("Unexpected frozen short-convolution configuration")
        super().__init__(
            hidden_size,
            hidden_size,
            kernel_size,
            groups=hidden_size,
            bias=False,
            **kwargs,
        )

    def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None):
        if cache is not None or output_final_state or cu_seqlens is not None:
            return unsupported()
        padded = F.pad(x, (0, 0, 3, 0))
        taps = self.weight[:, 0, :].float()
        values = []
        for start in range(0, x.shape[1], 1024):
            stop = min(start + 1024, x.shape[1])
            out = padded[:, start:stop].float() * taps[:, 0]
            for tap in range(1, 4):
                out.addcmul_(padded[:, start + tap : stop + tap].float(), taps[:, tap])
            values.append(F.silu(out).to(x.dtype))
        return torch.cat(values, dim=1), None


def flash_attention(
    q,
    k,
    v,
    num_heads,
    compatibility_mode=False,
    attn_mask=None,
    window_size=(-1, -1),
    return_attn_probs=False,
):
    if return_attn_probs:
        return unsupported()
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if compatibility_mode or attn_mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(
            1, 2
        )
    return windowed_attention(q, k, v, window_size).transpose(1, 2)


get_unpad_data = index_first_axis = pad_input = unsupported
chunk_gated_delta_rule = fused_recurrent_gated_delta_rule = gated_delta_rule
