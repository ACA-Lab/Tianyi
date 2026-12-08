"""Use the causal SDPA flag for CLIP text attention on MetaX C500."""

from functools import partial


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
