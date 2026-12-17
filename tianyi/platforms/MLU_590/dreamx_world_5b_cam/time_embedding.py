"""Project DreamX timesteps in FP32 while keeping the stored weights in BF16."""

from torch import nn
from torch.nn import functional as F


def project_time(layers, value):
    for layer in layers:
        if isinstance(layer, nn.Linear):
            bias = layer.bias.float() if layer.bias is not None else None
            value = F.linear(value, layer.weight.float(), bias)
        else:
            value = layer(value)
    return value
