"""Batch normalization and activation for the two face parsers."""

import torch.nn.functional as F

ACT_RELU = "relu"
ACT_LEAKY_RELU = "leaky_relu"
ACT_ELU = "elu"
ACT_NONE = "none"


def inplace_abn(
    x,
    weight,
    bias,
    running_mean,
    running_var,
    training=True,
    momentum=0.1,
    eps=1e-5,
    activation=ACT_LEAKY_RELU,
    slope=0.01,
    *args,
):
    if training:
        raise RuntimeError("HairFastGAN face parsing requires eval mode")
    shape = (1, -1) + (1,) * (x.ndim - 2)
    scale = (running_var + eps).rsqrt()
    if weight is not None and bias is not None:
        scale = scale * (weight.abs() + eps)
        y = (x - running_mean.view(shape)) * scale.view(shape) + bias.view(shape)
    else:
        y = (x - running_mean.view(shape)) * scale.view(shape)
    if activation == ACT_LEAKY_RELU:
        return F.leaky_relu(y, negative_slope=slope)
    if activation == ACT_ELU:
        return F.elu(y)
    return y


inplace_abn_sync = inplace_abn
