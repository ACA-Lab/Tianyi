"""CLIP text attention on MetaX C500."""

from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F


def _causal_attention(
    layer,
    forward,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    if attention_mask is not None or causal_attention_mask is None or output_attentions:
        return forward(
            hidden_states, attention_mask, causal_attention_mask, output_attentions
        )

    # CLIP builds a triangular mask here. Use the equivalent SDPA flag on C500.
    original = layer.is_causal
    layer.is_causal = True
    try:
        return forward(hidden_states)
    finally:
        layer.is_causal = original


def use_causal_sdpa(text_encoder):
    for layer in text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = partial(_causal_attention, attention, attention.forward)


def _clip_sdpa(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    **kwargs,
):
    scale = query.size(-1) ** -0.5 if scale is None else scale
    scores = (query.float() @ key.float().transpose(-1, -2)) * scale
    if is_causal:
        scores.masked_fill_(
            torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf
        )
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores.masked_fill_(~attn_mask, -torch.inf)
        else:
            scores += attn_mask.float()

    # Round the numerator to the CLIP input dtype before multiplying by V.
    # The softmax denominator still uses the original FP32 exponentials.
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    numerator = weights.to(query.dtype).float() @ value.float()
    return (numerator / weights.sum(-1, keepdim=True)).to(query.dtype)


def use_rounded_clip_weights(encoder):
    forward = encoder.forward

    def encode(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", _clip_sdpa):
            return forward(*args, **kwargs)

    encoder.forward = encode


def use_eager_clip(text_encoder):
    # C500 SDPA drops CLIP's causal mask for these FP16 text encoders.
    from types import MethodType

    from transformers.models.clip.modeling_clip import CLIPAttention

    for layer in text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)


def causal_attention(attn, hidden_states, **kwargs):
    # CLIP uses a triangular mask for fixed-length text inputs.
    batch, length, width = hidden_states.shape

    def split(projection):
        values = projection(hidden_states)
        return values.view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)

    output = F.scaled_dot_product_attention(
        split(attn.q_proj),
        split(attn.k_proj),
        split(attn.v_proj),
        is_causal=True,
        scale=attn.scale,
    )
    output = output.transpose(1, 2).reshape(batch, length, width)
    return attn.out_proj(output), None


def use_clip_attention(text_encoder):
    for block in text_encoder.text_model.encoder.layers:
        block.self_attn.forward = partial(causal_attention, block.self_attn)
