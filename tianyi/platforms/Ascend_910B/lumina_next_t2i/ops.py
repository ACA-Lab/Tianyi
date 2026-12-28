"""Single-device layers for Lumina-Next on Ascend 910B."""

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn


def linear(in_features, out_features, bias=True, **parallel_options):
    # One rank owns the whole weight matrix. The checkpoint supplies the initializer.
    return nn.Linear(in_features, out_features, bias=bias)


class FP32LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        )


def rotary(x, frequencies):
    real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = frequencies.unsqueeze(2).unbind(-1)
    return torch.stack(
        (real * cos - imag * sin, real * sin + imag * cos), dim=-1
    ).flatten(-2)


def attend(query, key, value, scale):
    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[2],
        "BSND",
        scale=scale,
        keep_prob=1.0,
    )[0]
