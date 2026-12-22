"""Generate images with Van Gogh Diffusion on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.van_gogh_diffusion import infer


def attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    **kwargs,
):
    # Only CLIP and text cross-attention use the 77-token sequence.
    if key.size(-2) != 77:
        return scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale, **kwargs
        )

    if scale is None:
        scale = query.size(-1) ** -0.5
    scores = (query.float() @ key.float().transpose(-2, -1)) * scale
    if is_causal:
        scores.masked_fill_(
            torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf
        )
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores.masked_fill_(~attn_mask, -torch.inf)
        else:
            scores += attn_mask.float()
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    # Round the numerator's weights before accumulating the value projection.
    result = weights.half().float() @ value.float()
    return (result / weights.sum(-1, keepdim=True)).half()


def group_norm(layer, eps, x):
    groups = layer.num_groups
    shape = (1, groups, -1, 1)
    values = x.float().reshape(len(x), groups, x.size(1) // groups, -1)
    variance, mean = torch.var_mean(values, dim=(2, 3), correction=0, keepdim=True)
    inv_std = (variance + eps).rsqrt().half().float()
    scale = layer.weight.float().view(shape) * inv_std
    bias = layer.bias.float().view(shape) - scale * mean.half().float()
    return torch.addcmul(bias, scale, values).half().reshape_as(x)


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = torch.tensor(layer.eps, dtype=torch.float16).item()
            layer.forward = partial(group_norm, layer, eps)
    return pipe


if __name__ == "__main__":
    with patch.object(F, "scaled_dot_product_attention", attention):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
