"""MLU native replacement for the FLA causal depthwise ShortConvolution."""

import torch
from torch import nn
from torch.nn import functional as F


class ShortConvolution(nn.Module):
    def __init__(self, hidden_size, kernel_size, activation=None, bias=False, **kwargs):
        super().__init__()
        if kwargs:
            raise TypeError(f"unsupported ShortConvolution options: {sorted(kwargs)}")
        if activation not in (None, "identity"):
            raise ValueError(f"unsupported ShortConvolution activation: {activation}")
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.weight = nn.Parameter(torch.empty(self.hidden_size, 1, self.kernel_size))
        self.register_parameter("bias", None)
        if bias:
            raise ValueError("SANA-WM uses ShortConvolution without bias")
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x, cache=None, **kwargs):
        if kwargs:
            raise TypeError(
                f"unsupported ShortConvolution forward options: {sorted(kwargs)}"
            )
        if cache is not None:
            raise RuntimeError(
                "SANA-WM bidirectional inference does not use ShortConvolution cache"
            )
        if x.device.type != "mlu" and not (
            not self.training and x.device.type == "cpu"
        ):
            raise RuntimeError(f"ShortConvolution input left MLU: {x.device}")
        if x.ndim != 3 or x.shape[-1] != self.hidden_size:
            raise ValueError(f"bad ShortConvolution input shape: {tuple(x.shape)}")
        # FLA's final kernel tap multiplies x[t]; left pad gives causal depthwise conv.
        channels_first = x.transpose(1, 2).contiguous()
        padded = F.pad(channels_first, (self.kernel_size - 1, 0))
        output = F.conv1d(padded, self.weight, self.bias, groups=self.hidden_size)
        return output.transpose(1, 2).contiguous(), None
