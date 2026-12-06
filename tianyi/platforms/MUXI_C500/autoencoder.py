"""Keep VAE decoder normalization stable on MetaX C500."""

from functools import partial

from torch.nn import GroupNorm
from torch.nn.functional import group_norm


def _group_norm_fp32(layer, value):
    return group_norm(
        value.float(),
        layer.num_groups,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).to(value.dtype)


def use_float32_decoder_group_norm(vae):
    for layer in vae.decoder.modules():
        if isinstance(layer, GroupNorm):
            layer.forward = partial(_group_norm_fp32, layer)
