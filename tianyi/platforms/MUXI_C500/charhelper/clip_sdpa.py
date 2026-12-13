"""Use causal SDPA for CharHelper's CLIP text encoder in Transformers 4.51."""

from functools import partial

from torch.nn.functional import scaled_dot_product_attention
from transformers.models.clip.modeling_clip import CLIPSdpaAttention


def _text_attention(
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

    # CLIPTextTransformer supplies its triangular mask separately from padding.
    batch, length, _ = hidden_states.shape

    def project(linear):
        return (
            linear(hidden_states)
            .view(batch, length, layer.num_heads, layer.head_dim)
            .transpose(1, 2)
        )

    states = scaled_dot_product_attention(
        project(layer.q_proj),
        project(layer.k_proj),
        project(layer.v_proj),
        dropout_p=layer.dropout if layer.training else 0.0,
        is_causal=True,
        scale=layer.scale,
    )
    return layer.out_proj(states.transpose(1, 2).reshape_as(hidden_states)), None


def use_causal_sdpa(text_encoder):
    for layer in text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        if isinstance(attention, CLIPSdpaAttention):
            attention.forward = partial(_text_attention, attention, attention.forward)
