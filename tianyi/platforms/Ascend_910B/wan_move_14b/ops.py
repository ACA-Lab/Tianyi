"""Wan-Move keeps the time projections and the output head in FP32."""

import torch
from torch import nn
from torch.nn import functional as F


class FloatLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.float(), self.bias.float())


class FloatLayerNorm(nn.LayerNorm):
    def forward(self, x):
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(
                x.float(), self.normalized_shape, weight, bias, self.eps
            )


def flash_attention(
    q,
    k,
    v,
    k_lens=None,
    dropout_p=0.0,
    causal=False,
    window_size=(-1, -1),
    version=None,
):
    if q.size(0) != 1 or window_size != (-1, -1):
        raise ValueError("Wan-Move expects one clip with full attention")
    if k_lens is not None:
        length = int(k_lens.item())
        k, v = k[:, :length], v[:, :length]

    output_dtype = q.dtype
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    q, k, v = (t.to(dtype).transpose(1, 2).contiguous() for t in (q, k, v))
    output = F.scaled_dot_product_attention(
        q, k, v, dropout_p=dropout_p, is_causal=causal
    )
    return output.transpose(1, 2).to(output_dtype)
