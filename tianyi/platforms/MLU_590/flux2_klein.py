"""Keep FLUX.2's FP64 rotary tables on a backend that supports FP64 arange."""

from functools import partial, wraps
from unittest.mock import patch

import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed
from torch.nn.functional import scaled_dot_product_attention

native_positions = Flux2PosEmbed.forward


def cpu_positions(position_embed, ids):
    if ids.device.type != "mlu":
        return native_positions(position_embed, ids)
    values = native_positions(position_embed, ids.cpu())
    return tuple(value.to(ids.device) for value in values)


def use_cpu_positions():
    Flux2PosEmbed.forward = cpu_positions


def masked_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    *,
    convert_boolean=False,
):
    if convert_boolean and attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill_(
            ~attn_mask, float("-inf")
        )
    if attn_mask is None or not attn_mask.is_floating_point() or is_causal or dropout_p:
        return scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale
        )
    # Qwen3 supplies an additive mask that already includes causal masking.
    scores = query.float() @ key.float().transpose(-1, -2)
    scores = scores * (scale or query.size(-1) ** -0.5) + attn_mask.float()
    return (scores.softmax(dim=-1) @ value.float()).to(query.dtype)


def use_fp32_masked_attention(pipe, *, convert_boolean=False):
    attention = partial(masked_attention, convert_boolean=convert_boolean)
    encode = pipe.text_encoder.forward

    @wraps(encode)
    def encode_text(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", attention):
            return encode(*args, **kwargs)

    pipe.text_encoder.forward = encode_text
