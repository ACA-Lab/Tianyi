"""Generate images with Van Gogh Diffusion on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.van_gogh_diffusion import infer
from tianyi.platforms.MUXI_C500._sd15_projections import use_fixed_projections
from tianyi.platforms.MUXI_C500.diffusion_noise import initial_noise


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


def first_time_projection(layer, x):
    # Round each 128-channel partial sum to FP16 before adding the bias.
    pieces = [
        F.linear(a.contiguous(), w.contiguous())
        for a, w in zip(x.split(128, dim=-1), layer.weight.split(128, dim=1))
    ]
    return torch.stack(pieces).sum(dim=0, dtype=x.dtype) + layer.bias


def spatial_projection(layer, x):
    # Match A100 Conv2d's separate FP16 bias on the spatial convolutions.
    return (
        F.conv2d(
            x,
            layer.weight,
            None,
            layer.stride,
            layer.padding,
            layer.dilation,
            layer.groups,
        )
        + layer.bias[None, :, None, None]
    )


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    pipe = infer.load_pipeline(config)
    use_fixed_projections(pipe.unet)
    first = pipe.unet.time_embedding.linear_1
    first.forward = partial(first_time_projection, first)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = torch.tensor(layer.eps, dtype=torch.float16).item()
            layer.forward = partial(group_norm, layer, eps)
        elif (
            isinstance(layer, torch.nn.Conv2d)
            and layer.kernel_size == (3, 3)
            and layer.padding_mode == "zeros"
            and layer.bias is not None
        ):
            layer.forward = partial(spatial_projection, layer)
    return pipe


if __name__ == "__main__":
    with (
        patch.object(F, "scaled_dot_product_attention", attention),
        patch.object(pipeline_stable_diffusion, "randn_tensor", initial_noise),
    ):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
